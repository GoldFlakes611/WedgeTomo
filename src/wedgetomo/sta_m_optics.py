"""Identify source-model updates separately from shifts of individual particles."""

from __future__ import annotations

import math
from pathlib import Path
from xml.etree.ElementTree import Element

import numpy as np
from pydantic import JsonValue

from . import sta_warp, ts_xml
from . import warp_native as xml
from .geometry import require


def knots(field: Element) -> tuple[list[int], list[float]]:
    axes = "XYZW"[: 4 if "Duration" in field.attrib else 3]
    size = [
        int(field.attrib[key])
        for key in ("Width", "Height", "Depth", "Duration")[: len(axes)]
    ]
    require(
        min(size) > 0 and len(field) == math.prod(size),
        f"incomplete M grid {field.tag}",
    )
    points = {}
    for node in field:
        index = tuple(int(node.attrib[key]) for key in axes)
        require(
            node.tag == "Node"
            and index not in points
            and all(0 <= i < n for i, n in zip(index, size, strict=True)),
            f"invalid M grid indices {field.tag}",
        )
        points[index] = xml.number(node.get("Value"))
    return size, [points[k] for k in sorted(points)]


def numbers(text: str, sep: str = ",") -> list[float]:
    return [xml.number(x) for x in text.split(sep)] if text else []


def dose_fractions(path: Path, tilts: int) -> tuple[float, ...]:
    """M interpolates trajectory components in normalized source dose, not row order."""
    doc = xml.xml(path.read_bytes(), "TiltSeries")
    dose = [np.float32(xml.number(x)) for x in ts_xml.lines(doc, "Dose")]
    require(
        len(dose) == tilts
        and tilts >= 2
        and np.isfinite(dose).all()
        and min(dose) >= 0
        and max(dose) > min(dose),
        "M trajectories require distinct exposures in tilt order",
    )
    start, span = min(dose), max(dose) - min(dose)
    return tuple(float((q - start) / span) for q in dose)


def inspect(
    path: Path, warp: sta_warp.State
) -> tuple[tuple[str, ...], dict[str, JsonValue]]:
    """Check fixed source associations and expose the actual M grids.

    Keep the native XML for all continuations, including fields that cannot
    be represented by a rigid RELION tilt table.
    """
    geometry = warp.geometry
    assert geometry
    rows = geometry.rows
    root = xml.xml(path.read_bytes(), "TiltSeries")
    cal = warp.acquisition.calibration
    dim = numbers(root.attrib["VolumeDimensionsAngstrom"])
    require(
        len(dim) == 3
        and np.allclose(
            dim, np.array(warp.grid_xyz) * cal.pitch_A, rtol=5e-7, atol=0.0005
        )
        and root.get("AreAnglesInverted") == str(geometry.inverted)
        and root.get("DataDirectory") == "tomostar"
        and tuple(ts_xml.lines(root, "MoviePath")) == tuple(v.source.name for v in rows)
        and tuple(ts_xml.lines(root, "UseTilt")) == tuple(str(v.enabled) for v in rows),
        "changed M volume, projection identity, visibility or defocus hand",
    )
    for key, expected, tol in [
        ("Dose", [v.source.prior_e_A2 for v in rows], 0.00005),
        ("Angles", [v.tilt_deg for v in rows], 0.00005),
        ("AxisAngle", [v.axis_deg for v in rows], 0.00005),
        ("AxisOffsetX", [v.offset_A[0] for v in rows], 0.0005),
        ("AxisOffsetY", [v.offset_A[1] for v in rows], 0.0005),
    ]:
        actual = [xml.number(x) for x in ts_xml.lines(root, key)]
        require(
            len(actual) == len(rows)
            and np.allclose(expected, actual, rtol=0, atol=tol),
            f"changed base M {key} association",
        )
    require(
        tuple(xml.number(root.get("LevelAngle" + a)) for a in "XY")
        == geometry.level_deg,
        "changed M specimen level",
    )
    changed = set()
    ctf = xml.options(root, "CTF")
    xml.expect(ctf, Voltage=cal.voltage_kV, Amplitude=cal.amplitude_contrast)
    cs = xml.number(ctf["Cs"])
    if not math.isclose(cs, cal.spherical_aberration_mm, rel_tol=5e-7):
        changed.add("spherical aberration")
    odd, even = (numbers(ctf[f"ZernikeCoeffs{k}"], ";") for k in ("Odd", "Even"))
    if any(odd + even):
        changed.add("Zernike aberrations")
    mag = numbers(root.attrib["MagnificationCorrection"])
    require(
        len(mag) == 4 and mag[0] * mag[3] > mag[1] * mag[2],
        "invalid M magnification handedness",
    )
    if mag != [1, 0, 0, 1]:
        changed.add("magnification")
    global_scale = xml.number(root.get("Weight"))
    b = xml.number(root.get("Bfactor"))
    require(global_scale >= 0, "negative M global weight")
    if global_scale != 1 or b != 0:
        changed.add("item weights")
    for tag, series in [
        ("CTF", [v.mean_um for v in rows]),
        ("CTFDefocusDelta", [v.split_um for v in rows]),
        ("CTFDefocusAngle", [v.azimuth_deg for v in rows]),
        ("CTFPhase", [v.phase_pi for v in rows]),
    ]:
        fitted = xml.grid(root, tag, len(rows))
        if tuple(series) != fitted:
            changed.add("phase" if tag == "CTFPhase" else "defocus")
    grids: dict[str, JsonValue] = {}
    for name, kind, default in [
        ("MovementX", "image warp", 0),
        ("MovementY", "image warp", 0),
        *((f"VolumeWarp{a}", "volume warp", 0) for a in "XYZ"),
        *((f"Angle{a}", "stage angles", 0) for a in "XYZ"),
        ("DoseBfacs", "tilt weights", 0),
        ("DoseBfacsDelta", "tilt weights", 0),
        ("DoseBfacsAngle", "tilt weights", 0),
        ("DoseWeights", "tilt weights", 1),
        ("LocationBfacs", "location weights", 0),
        ("LocationWeights", "location weights", 1),
    ]:
        size, values = knots(xml.child(root, "Grid" + name))
        if kind in ("image warp", "stage angles", "tilt weights"):
            require(size[2] in (1, len(rows)), f"wrong tilt count in M {name}")
        if name.endswith("Weights"):
            require(min(values) >= 0, f"negative M {name}")
        if any(v != default for v in values):
            changed.add(kind)
        grids[name] = dict(size=[*size], minimum=min(values), maximum=max(values))
    return tuple(sorted(changed)), dict(
        magnification=[*mag],
        cs_mm=cs,
        zernike_odd=[*odd],
        zernike_even=[*even],
        global_weight=global_scale,
        bfactor_A2=b,
        grids=grids,
    )
