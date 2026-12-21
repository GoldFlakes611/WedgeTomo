"""Read-only discovery and validation of a single uncorrected MDOC/TIFF acquisition."""

import math
import struct
import warnings
from pathlib import Path

import mrcfile
import numpy as np
from PIL import Image, TiffImagePlugin

from . import mdoc, tiff
from .geometry import require
from .measured import XY, Series
from .recipes import Import
from .storage import Record, digest, regular


def _movies(directory: Path) -> dict[str, Path]:
    require(
        directory.is_dir()
        and not directory.is_symlink()
        and directory.resolve() == directory,
        f"missing or unsafe movie directory {directory}",
    )
    files = {
        p.name: p for p in directory.iterdir() if p.suffix.lower() in (".tif", ".tiff")
    }
    require(
        files and all(regular(file) for file in files.values()),
        "missing or unsafe TIFF movie",
    )
    require(
        len({key.casefold() for key in files}) == len(files), "ambiguous TIFF names"
    )
    return files


def freeze(path: Path, options: Record) -> Record:
    """Freeze every selected input when saving a definition, including optional gain."""
    base = path.parent
    if base.name == "metadata":
        base = base.parent
    directory = Path(options["movies"]) if "movies" in options else base / "frames"
    require(not directory.is_symlink(), "unsafe movie directory")
    directory = directory.resolve(strict=True)
    files = _movies(directory)
    gain: Path | None
    if "gain" in options:
        gain = Path(options["gain"])
    else:
        candidates = [
            p
            for p in (base / "gain" / "gain_ref.mrc", base / "gain_ref.mrc")
            if p.exists() or p.is_symlink()
        ]
        require(len(candidates) < 2, "ambiguous gain references, supply --gain")
        gain = candidates[0] if candidates else None
    known = {name: digest(file) for name, file in sorted(files.items())}
    if gain is not None:
        require(regular(gain), "missing or unsafe gain reference")
        gain = gain.resolve(strict=True)
        known["gain"] = digest(gain)
    require(len(set(known.values())) == len(known), "duplicated acquisition content")
    return {
        **options,
        "movies": str(directory),
        "gain": str(gain) if gain else None,
        "dependencies": known,
    }


def _decode(file: Path, xy: XY, frames: int, pitch: float) -> None:
    ranges = tiff.directories(file, frames)
    with Image.open(file, formats=["TIFF"]) as image:
        if not isinstance(image, TiffImagePlugin.TiffImageFile):
            raise ValueError("expected TIFF movie")
        require(image.n_frames == frames, f"frame count mismatch for {file.name}")
        size = file.stat().st_size
        for frame in range(frames):
            image.seek(frame)
            fields = image.tag_v2
            unit = fields.get(
                296, 2
            )  # TIFF defaults to inches when a resolution is present.
            if 282 in fields or 283 in fields or 296 in fields:
                require(
                    unit in (1, 2, 3) and 282 in fields and 283 in fields,
                    "incomplete TIFF resolution",
                )
                xres, yres = float(fields[282]), float(fields[283])
                require(
                    math.isfinite(xres)
                    and xres > 0
                    and math.isclose(xres, yres, rel_tol=1e-6)
                    and (
                        unit == 1
                        or all(
                            math.isclose(
                                (2.54e8 if unit == 2 else 1e8) / resolution,
                                pitch,
                                rel_tol=1e-6,
                            )
                            for resolution in (xres, yres)
                        )
                    ),
                    f"TIFF resolution conflicts with MDOC sampling for {file.name}",
                )
            require(
                image.size == xy
                and image.mode == "L"
                and fields.get(258) == (8,)
                and fields.get(339, (1,)) == (1,)
                and fields.get(254, 0) == 0
                and fields.get(255, 1) == 1
                and fields.get(266, 1) == 1
                and fields.get(277, 1) == 1
                and fields.get(284, 1) == 1
                and fields.get(317, 1) == 1
                and fields.get(262) == 1
                and fields.get(274, 1) == 1
                and fields.get(259) in (1, 5),
                f"expected raw, unrotated uint8 grayscale TIFF at detector size for {file.name}",
            )
            tiff.strips(
                ranges,
                size,
                xy,
                fields.get(278, xy[1]),
                fields.get(259) == 1,
                fields[273],
                fields[279],
            )
            image.load()
    tiff.disjoint(ranges)


def _movie(file: Path, spec: mdoc.Metadata, movie: mdoc.Movie) -> None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            _decode(file, spec.detector_xy, movie.frames, spec.angpix)
    except (
        SyntaxError,
        UserWarning,
        KeyError,
        struct.error,
        EOFError,
        IndexError,
        TypeError,
        OverflowError,
        ZeroDivisionError,
        Image.DecompressionBombError,
    ) as exc:
        raise ValueError(f"unsupported or malformed TIFF {movie.filename}") from exc


def _gain(path: Path, xy: XY) -> None:
    x, y = xy
    require(
        regular(path)
        and path.resolve() == path
        and path.stat().st_size == 1024 + 4 * x * y,
        "wrong acquisition gain file size or link",
    )
    with mrcfile.mmap(path, mode="r") as m:
        h = m.header
        raw = h.tobytes()
        require(
            raw[208:212] == b"MAP "
            and raw[212:214] in (b"DA", b"DD")
            and not any(raw[96:104] + raw[112:152] + raw[160:196])
            and (raw[104:108], raw[152:160])
            in ((bytes(4), bytes(8)), (b"    ", b"IMOD\x0c\x00\x00\x00")),
            "unexpected gain metadata or IMOD flags",
        )
        require(
            m.data.shape == (y, x)
            and h.mode == 2
            and m.data.dtype == np.dtype("<f4")
            and int(h.nversion) in (20140, 20141)
            and h.nsymbt == 0
            and h.ispg == 0
            and (h.nxstart, h.nystart, h.nzstart) == (0, 0, 0)
            and h.origin.tolist() == (0, 0, 0)
            and (h.mapc, h.mapr, h.maps) == (1, 2, 3)
            and (h.mx, h.my, h.mz) == (x, y, 1)
            and h.cellb.tolist() == (90, 90, 90),
            "unsupported gain grid or axes",
        )
        require(
            np.isfinite(m.data).all() and m.data.min() > 0,
            "expected positive finite gain",
        )


def inspect(p: Import, path: Path) -> tuple[Record, dict[str, Path]]:
    spec = mdoc.read(path, p.angpix)
    files = {"source.mdoc": path}
    movies = _movies(Path(str(p.movies)))
    expected = {m.filename for m in spec.movies}
    require(
        set(movies) == expected,
        f"TIFF inventory differs, missing {sorted(expected - movies.keys())}, unexpected {sorted(movies.keys() - expected)}",
    )
    dependencies = p.dependencies or {}
    require(
        set(dependencies) == expected | ({"gain"} if p.gain else set())
        and len(set(dependencies.values())) == len(dependencies),
        "inconsistent or duplicate acquisition dependency",
    )
    if p.gain:
        gain = Path(p.gain)
        require(
            regular(gain) and digest(gain) == dependencies["gain"],
            "changed gain reference",
        )
        _gain(gain, spec.detector_xy)
        files["gain.mrc"] = gain
    views = []
    for movie in spec.movies:
        file = movies[movie.filename]
        sha = dependencies[movie.filename]
        require(digest(file) == sha, f"movie digest mismatch for {movie.filename}")
        _movie(file, spec, movie)
        role = f"movie-{movie.section:04}.tif"
        files[role] = file
        views.append({**movie.model_dump(mode="json"), "sha256": sha, "role": role})
    unknown = [
        name
        for name, value in (
            ("producer version", None),
            ("gain reference", p.gain),
            ("voltage", spec.voltage_kv),
            ("exposure dose", spec.movies[0].exposure_e_A2),
            ("prior dose", spec.movies[0].pre_exposure_e_A2),
            ("physical handedness", None),
            ("CTF", None),
        )
        if value is None
    ]
    return {
        "source_profile": "wedge.serialem-mdoc/1",
        "producer": "SerialEM",
        "producer_version": None,
        "series_id": spec.series_id,
        "acquisition": spec.model_dump(mode="json", exclude={"movies"}),
        "coordinates": "TIFF file order, +X increasing column and +row increasing row",
        "angpix": spec.angpix,
        "sampling_source": spec.sampling_source,
        "stack_xy": list(spec.detector_xy),
        "frames": sum(v.frames for v in spec.movies),
        "views": views,
        "ordered_ids": [m.id for m in spec.movies],
        "excluded": {},
        "applied": [],
        "unknown": unknown,
        "physical_hand": None,
        "mdoc_sha256": p.sha256,
        "gain_sha256": dependencies.get("gain"),
        "eligibility": {
            "inspect": "available",
            "associate": "link to a matching measured import with --acquisition",
            "align": "requires prepared projections",
            "reconstruct": "no aligned pixels or fitted geometry",
            "motion": "no qualified raw motion job",
        },
    }, files


def match(series: Series, record: Record) -> None:
    """Cross-check an explicit raw lineage pin. Section index remains independent of acquisition order."""
    data = record["metadata"]
    raw = data["acquisition"]
    observed = series.acquisition
    require(
        series.series_id == data["series_id"]
        and observed.metadata.sha256 == data["mdoc_sha256"]
        and list(observed.detector_xy) == raw["detector_xy"]
        and observed.sampling.angpix == raw["angpix"]
        and observed.voltage_kv == raw["voltage_kv"]
        and observed.nominal_axis_deg == raw["nominal_axis_deg"],
        "measured acquisition metadata conflicts with raw source",
    )
    if series.gain:
        require(
            data["gain_sha256"] == series.gain.sha256,
            "gain differs from pinned acquisition",
        )
    require(len(series.views) == len(data["views"]), "raw acquisition size differs")
    for v, movie in zip(series.views, data["views"], strict=True):
        require(
            Path(v.movie.path).name == movie["filename"]
            and v.movie.sha256 == movie["sha256"]
            and v.id == movie["id"]
            and v.acquisition == movie["acquisition"]
            and v.frames == movie["frames"]
            and v.section == movie["section"]
            and v.nominal_deg == movie["nominal_deg"],
            f"view {v.id} differs from pinned acquisition",
        )
        if movie["pre_exposure_e_A2"] is not None:
            require(
                v.pre_exposure_e_A2 == movie["pre_exposure_e_A2"],
                f"prior dose for {v.id} differs from pinned acquisition",
            )
    mdoc.check_dose(
        (v.acquisition, v.pre_exposure_e_A2, movie["exposure_e_A2"])
        for v, movie in zip(series.views, data["views"], strict=True)
    )


def check_sidecar(series: Series, base: Path) -> None:
    """If the supplied sidecar is an MDOC, a checksum alone is insufficient."""
    acquisition = series.acquisition
    sidecar = base / acquisition.metadata.path
    if sidecar.suffix.lower() != ".mdoc":
        # Recognize the supported ZValue layout even if its suffix was lost.
        with sidecar.open("rb") as stream:
            prefix = stream.read(16_000_000)
        require(
            not (
                b"SerialEM:" in prefix
                and b"ZValue" in prefix
                and b"SubFramePath" in prefix
            ),
            "SerialEM MDOC requires its original ImageFile.mdoc name",
        )
        return
    measured = mdoc.read(sidecar, acquisition.sampling.angpix)
    require(
        series.series_id == measured.series_id
        and acquisition.detector_xy == measured.detector_xy
        and acquisition.voltage_kv == measured.voltage_kv
        and acquisition.nominal_axis_deg == measured.nominal_axis_deg
        and len(series.views) == len(measured.movies),
        "contradictory measured and MDOC acquisition",
    )
    if measured.sampling_source == "supplied":
        require(
            acquisition.sampling.origin in ("assumed", "override"),
            "explain supplied acquisition sampling",
        )
    if series.gain is not None:
        _gain(base / series.gain.path, measured.detector_xy)
    mdoc.check_dose(
        (v.acquisition, v.pre_exposure_e_A2, movie.exposure_e_A2)
        for v, movie in zip(series.views, measured.movies, strict=True)
    )
    for view, movie in zip(series.views, measured.movies, strict=True):
        require(
            view.section == movie.section
            and view.acquisition == movie.acquisition
            and view.nominal_deg == movie.nominal_deg
            and view.frames == movie.frames
            and Path(view.movie.path).name == movie.filename
            and view.id == movie.id,
            f"conflicting MDOC mapping at section {view.section}",
        )
        if movie.pre_exposure_e_A2 is not None:
            require(
                view.pre_exposure_e_A2 == movie.pre_exposure_e_A2,
                "MDOC prior dose differs from record",
            )
        _movie(base / view.movie.path, measured, movie)
