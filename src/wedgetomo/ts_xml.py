"""Physical Warp tilt geometry, serializable CTF grids and their native readback."""

import math
from xml.etree import ElementTree as ET

from . import science as s
from . import warp_native as native
from .geometry import require
from .storage import Record
from .ts_plan import Series

OPTICS = ("CTF", "CTFDefocusDelta", "CTFDefocusAngle", "CTFPhase")


def settings(raw: bytes, cfg: Series) -> None:
    tree = native.xml(raw, "Settings")
    native.expect(
        native.options(tree, "Import"),
        DataFolder="data",
        ProcessingFolder="proc",
        Extension="*.tomostar",
        PixelSize=cfg.pitch,
        CorrectDefects=False,
        CorrectGain=False,
        GainPath="",
        DefectsPath="",
        BinTimes=0,
        DosePerAngstromFrame=0,
        DoRecursiveSearch=False,
    )
    native.expect(
        native.options(tree, "Tomo"), DimensionsX=512, DimensionsY=512, DimensionsZ=128
    )


def optical_row(v: s.Exposure, pitch: float) -> tuple[float, ...]:
    """Global underfocus at the specimen center to Warp's N/2 reference."""
    t = math.radians(v.effective_deg)
    if not v.focus or v.focus.phase_rad is None:
        raise ValueError("missing per-view optical estimate")
    f = v.focus
    assert f.phase_rad is not None
    dz = 0.5 * pitch * (math.cos(t) - math.sin(t))
    return (
        (f.u_A + f.v_A + 2 * dz) / 20000,
        (f.u_A - f.v_A) / 10000,
        f.azimuth_deg,
        f.phase_rad / math.pi,
    )


def transfer(raw: bytes, cfg: Series, directory: str) -> bytes:
    """Render a new worker input without changing the archived import XML."""
    doc = native.xml(raw, "TiltSeries")
    doc.set("DataDirectory", directory)
    for item in native.child(doc, "CTF"):
        if item.get("Name") == "PixelSize":
            item.set("Value", str(cfg.pitch))
    for name, values in zip(
        OPTICS,
        zip(*(optical_row(v, cfg.pitch) for v in cfg.rows), strict=True),
        strict=True,
    ):
        target = native.child(doc, "Grid" + name)
        require(native.grid(doc, name) == (0.0,), "unexpected prior optical correction")
        target.remove(target[0])
        target.set("Depth", str(len(values)))
        for i, x in enumerate(values):
            ET.SubElement(target, "Node", X="0", Y="0", Z=str(i), Value=f"{x:.12g}")
    result: bytes = ET.tostring(doc, encoding="utf-8", xml_declaration=True)
    return result


def lines(tree: ET.Element, name: str) -> tuple[str, ...]:
    field = native.child(tree, name)
    require(not field.attrib and not len(field), "expected a plain Warp tilt vector")
    return tuple((field.text or "").strip().splitlines())


def _check_grids(doc: ET.Element, cfg: Series, corrected: bool) -> None:
    native.expect(
        native.options(doc, "CTF"),
        PixelSize=cfg.pitch if corrected else 1.0,
        Voltage=300,
        Cs=2.7,
        Cc=2.7,
        Amplitude=0.07,
        Scale=1,
        Bfactor=0,
        BfactorAngle=0,
        BfactorDelta=0,
        Thickness=0,
        BeamTilt="0,0",
        BeamTilt2="1,0,1",
        ZernikeCoeffsOdd="",
        ZernikeCoeffsEven="",
        Distortion="1, 0, 0, 1",
        PixelSizeDeltaPercent=0,
        PixelSizeAngle=0,
    )
    for name in (
        "MovementX",
        "MovementY",
        "AngleX",
        "AngleY",
        "AngleZ",
        "DoseBfacs",
        "DoseBfacsDelta",
        "DoseBfacsAngle",
        "LocationBfacs",
        "DoseWeights",
        "LocationWeights",
    ):
        require(
            native.grid(doc, name) == (float(name.endswith("Weights")),),
            "unexpected Warp local corrections",
        )
    for axis in "XYZ":
        field = native.child(doc, "GridVolumeWarp" + axis)
        require(
            field.attrib == dict(Width="1", Height="1", Depth="1", Duration="1")
            and len(field) == 1
            and field[0].tag == "Node"
            and field[0].attrib == dict(X="0", Y="0", Z="0", W="0", Value="0"),
            "expected identity volume warp",
        )
    if not corrected:
        require(
            all(native.grid(doc, name) == (0.0,) for name in OPTICS),
            "unexpected Warp estimates on import",
        )
        return
    grids = [native.grid(doc, name, len(cfg.rows)) for name in OPTICS]
    for v, values in zip(cfg.rows, zip(*grids, strict=True), strict=True):
        expected = optical_row(v, cfg.pitch)
        # Validate both principal defocus values, including the signed
        # separation and the angle in the original, unresampled detector.
        mean, delta, angle, phase = (
            x - y for x, y in zip(values, expected, strict=True)
        )
        require(
            1e4 * (abs(mean) + 0.5 * abs(delta)) <= 0.05
            and abs(angle) <= 0.0005
            and abs(phase) * math.pi <= 1e-5,
            f"Warp CTF transfer or depth convention changed for {v.id}",
        )


def geometry(raw: bytes, cfg: Series, *, corrected: bool) -> Record:
    """Recover each physical offset by evaluating the inverse at the Warp origin."""
    doc = native.xml(raw, "TiltSeries")
    native.expect(
        doc.attrib,
        AreAnglesInverted=False,
        PlaneNormal="0, 0, 0",
        LevelAngleX=0,
        LevelAngleY=0,
        MagnificationCorrection="1, 0, 0, 1",
        Bfactor=0,
        Weight=1,
        UnselectFilter=False,
        UnselectManual="",
    )
    dims = tuple(
        native.number(x) for x in doc.get("ImageDimensionsAngstrom", "").split(",")
    )
    volume = tuple(
        native.number(x) for x in doc.get("VolumeDimensionsAngstrom", "").split(",")
    )
    # ImportAlignments stores its 2D FOV calculation depth (1 Å). The actual
    # volume depth comes from the settings and the completed worker task.
    require(
        len(dims) == 2
        and all(abs(x - 512 * cfg.pitch) <= 0.0005 for x in dims)
        and volume == (*dims, 1.0),
        "wrong Warp FOV scale",
    )
    require(
        lines(doc, "MoviePath") == cfg.movies
        and lines(doc, "UseTilt") == ("True",) * len(cfg.rows)
        and lines(doc, "SimulatedScale") == ("0|1;1|1",),
        "missing, rejected or reordered Warp movie",
    )
    vectors = [
        tuple(native.number(t) for t in lines(doc, k))
        for k in (
            "Angles",
            "AxisAngle",
            "AxisOffsetX",
            "AxisOffsetY",
            "Dose",
            "FOVFraction",
        )
    ]
    maximum = 0.0
    for v, t, a, x, y, dose, fov in zip(cfg.rows, *vectors, strict=True):
        if not v.transform or v.prior_e_A2 is None:
            raise ValueError("incomplete fitted ledger")
        theta = math.radians(v.effective_deg)
        u, w = v.transform.inverse(
            255.5 + 0.5 * (math.cos(theta) + math.sin(theta)), 256.0
        )
        error = max(abs(x - (u - 256) * cfg.pitch), abs(y - (w - 256) * cfg.pitch))
        require(
            abs(t + v.effective_deg) <= 0.00005
            and abs(a - cfg.axis) <= 0.00005
            and abs(dose - v.prior_e_A2) <= 0.00005
            and 0 < fov <= 1
            and error <= 0.0005,
            f"wrong Warp tilt, axis, dose, field of view or offset for {v.id}",
        )
        maximum = max(maximum, error)
    _check_grids(doc, cfg, corrected)
    return dict(count=len(cfg.rows), max_offset_error_A=maximum)


def summary(raw: bytes, cfg: Series, xml: bytes) -> None:
    from .bundle import parse_json

    items = parse_json(raw.decode("utf-8-sig"))
    if not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
        raise ValueError("expected one processed tilt series")
    item = items[0]
    require(item.get("Tilts") == list(cfg.movies), "wrong tilt series in Warp summary")
    doc = native.xml(xml, "TiltSeries")
    tilts = tuple(native.number(t) for t in lines(doc, "Angles"))
    native.expect(
        item,
        Path="S4.tomostar",
        ProcessingStatus=1,
        MinTilt=min(tilts),
        MaxTilt=max(tilts),
    )
    for name, key in (
        ("AxisAngle", "Axis"),
        ("AxisOffsetX", "ShiftX"),
        ("AxisOffsetY", "ShiftY"),
    ):
        data = [native.number(t) for t in lines(doc, name)]
        if name != "AxisAngle":
            data = list(map(abs, data))
        for field, value in (
            ("Min", min(data)),
            ("Max", max(data)),
            ("Mean", math.fsum(data) / len(data)),
        ):
            require(
                abs(native.number(item.get(field + key)) - value) <= 0.0005,
                "inconsistent Warp geometry summary",
            )
