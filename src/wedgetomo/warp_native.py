"""Read Warp's reported grids and image products in stored detector coordinates."""

import math
import re
import struct
from dataclasses import dataclass
from xml.etree import ElementTree as ET

import numpy as np
from numpy.typing import NDArray

from . import pixelio
from . import science as s
from .bundle import parse_json
from .fields import Block
from .geometry import require
from .storage import Record, encode
from .warp_plan import Run


def xml(raw: bytes, tag: str) -> ET.Element:
    text = raw.decode("utf-8-sig")
    require("<!" not in text, "unexpected Warp document declaration")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError("invalid Warp XML") from exc
    require(root.tag == tag, "unexpected Warp XML root")
    return root


def child(doc: ET.Element, tag: str) -> ET.Element:
    items = doc.findall(tag)
    require(len(items) == 1, f"missing or ambiguous Warp {tag}")
    return items[0]


def options(doc: ET.Element, tag: str) -> dict[str, str]:
    group = child(doc, tag)
    result: dict[str, str] = {}
    for node in group:
        key = node.attrib.get("Name", "")
        require(
            node.tag == "Param"
            and key
            and key not in result
            and node.attrib.keys() == {"Name", "Value"}
            and not len(node),
            f"invalid or duplicate Warp parameter in {tag}",
        )
        result[key] = node.attrib["Value"]
    return result


def number(raw: object) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (float, int, str)):
        raise ValueError("expected numerical Warp measurement")
    if isinstance(raw, str):
        require(
            re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", raw.strip()),
            "invalid Warp numeric field",
        )
    value = float(raw)
    require(math.isfinite(value), "nonfinite Warp measurement")
    return value


def expect(values: Record, **target: object) -> None:
    for key, ref in target.items():
        value = values.get(key)
        if type(ref) in (float, int):
            match = math.isclose(number(value), number(ref), abs_tol=1e-9, rel_tol=5e-7)
        elif isinstance(ref, bool) and isinstance(value, str):
            match = value == str(ref)
        else:
            match = type(value) is type(ref) and value == ref
        require(match, f"conflicting Warp parameter {key}")


def fields(values: Record, **target: object) -> None:
    """JSON task records retain types that the XML text does not carry."""
    for key, ref in target.items():
        value = values.get(key)
        if type(ref) is float:
            match = type(value) in (int, float) and math.isclose(
                number(value), number(ref), abs_tol=1e-9, rel_tol=5e-7
            )
        elif isinstance(ref, dict):
            match = isinstance(value, dict) and encode(ref) == encode(value)
        else:
            match = key in values and type(value) is type(ref) and value == ref
        require(match, f"conflicting Warp task field {key}")


def grid(doc: ET.Element, name: str, n: int = 1) -> tuple[float, ...]:
    field = child(doc, "Grid" + name)
    require(
        field.attrib
        == dict(
            Width="1", Height="1", Depth=str(n), MarginX="0", MarginY="0", MarginZ="0"
        )
        and len(field) == n,
        "incorrect global Warp grid",
    )
    values = []
    for i, node in enumerate(field):
        value = node.attrib.get("Value", "")
        require(
            node.tag == "Node"
            and node.attrib == dict(X="0", Y="0", Z=str(i), Value=value)
            and not len(node),
            "ambiguous Warp knot indices",
        )
        values.append(number(value))
    return tuple(values)


def raster(
    raw: bytes, xy: tuple[int, int], pitch: float, *, half: bool
) -> pixelio.Float:
    """Warp writes averages as MRC mode 12 and fit spectra as mode 2."""
    stamp = (*xy, 1)
    require(
        len(raw) == 1024 + math.prod(xy) * (2 if half else 4)
        and struct.unpack_from("<10i", raw)
        == (*stamp, 12 if half else 2, 0, 0, 0, *stamp)
        and struct.unpack_from("<3f3i", raw, 52) == (90.0, 90.0, 90.0, 1, 2, 3)
        and struct.unpack_from("<ii", raw, 88) == (0, 0)
        and raw[84:196] == bytes(112)
        and struct.unpack_from("<3f", raw, 196) == (0, 0, 0)
        and raw[208:216] == b"MAP DA\0\0"
        and raw[216:1024] == bytes(808)
        and all(
            math.isclose(c / n, pitch, rel_tol=1e-6)
            for c, n in zip(struct.unpack_from("<3f", raw, 40), stamp, strict=True)
        ),
        "Warp image mode, scale or detector layout differs",
    )
    values = (
        np.frombuffer(raw, dtype="<f2" if half else "<f4", offset=1024)
        .reshape(xy[::-1])
        .astype("<f4")
    )
    require(
        np.isfinite(values).all() and np.ptp(values) > 0,
        "empty or nonfinite Warp image",
    )
    # Warp computes extrema before the conversion to mode 12. The pinned
    # writer leaves DMEAN and RMS zero, including on the mode 2 spectrum.
    low, high = struct.unpack_from("<2f", raw, 76)
    require(
        math.isfinite(low)
        and math.isfinite(high)
        and low < high
        and np.array_equal(
            np.asarray((low, high), dtype="<f2" if half else "<f4"),
            (values.min(), values.max()),
        ),
        "Warp extrema disagree with stored pixels",
    )
    return values


@dataclass(frozen=True)
class Shift:
    path: s.Trajectory
    block: Block
    xy_A: NDArray[np.float64]


def movement(doc: ET.Element, raw: bytes, frames: int) -> Shift:
    measured = parse_json(raw.decode("utf-8-sig"))
    if (
        not isinstance(measured, dict)
        or measured.keys() != {"0_0"}
        or not isinstance(measured["0_0"], dict)
        or measured["0_0"].keys() != {"x", "y"}
    ):
        raise ValueError("expected one XY motion sample per frame")
    axes = []
    for axis in ("x", "y"):
        seq = measured["0_0"][axis]
        require(
            isinstance(seq, list)
            and len(seq) == frames
            and all(type(v) in (float, int) for v in seq),
            "invalid frame trajectory",
        )
        actual = np.array(seq, dtype="<f8")
        a, b, c = grid(doc, "Movement" + axis.upper(), 3)
        (local,) = grid(doc, "LocalMovement" + axis.upper())
        # The three global Einspline knots have natural end conditions.
        # At normalized time t the second derivative is triangular, peaking
        # at the middle knot. Add the single spatially constant local term.
        t = np.linspace(0.0, 2.0, frames)
        u = np.minimum(t, 2.0 - t)
        expected = (
            local
            + np.interp(t, [0.0, 1.0, 2.0], [a, b, c])
            + (a - 2 * b + c) * (u**3 - u) / 4
        )
        require(
            np.isfinite(actual).all()
            and np.allclose(actual, expected, rtol=2e-6, atol=2e-5),
            "motion samples disagree with temporal knots",
        )
        axes.append(actual)
    xy = np.column_stack(axes)
    early = np.diff(xy, axis=0)[: max(1, (frames - 1) // 3)]
    mean = float(np.mean(np.linalg.norm(early, axis=1)))
    require(
        math.isclose(
            number(doc.get("MeanFrameMovement")), mean, rel_tol=3e-6, abs_tol=2e-5
        ),
        "Warp early movement disagrees with trajectory",
    )
    block = Block.pack(xy.reshape(frames, 1, 1, 2), ("time", "y", "x", "xy"), "Å")
    path = s.Trajectory(
        block=block.spec.id,
        basis="samples",
        boundary="discrete",
        knots_tyx=(frames, 1, 1),
        origin_txy=(0.0, 0.0, 0.0),
        step_txy=(1.0, 1.0, 1.0),
    )
    return Shift(path, block, xy)


def average(
    full: pixelio.Float, odd: pixelio.Float, even: pixelio.Float, frames: int
) -> tuple[pixelio.Float, float, float]:
    # ExportMovie.cs multiplies only the full image by the frame count.
    image = full / np.float32(frames)
    delta = (image - odd - even) / np.max(np.abs(image))
    peak = float(np.abs(delta).max())
    rms = math.sqrt(float(np.mean(delta * delta, dtype=np.float64)))
    require(
        peak <= 0.005 and rms <= 0.002,
        "Warp odd and even frames disagree with full sum",
    )
    return image, peak, rms


def optics(doc: ET.Element, run: Run) -> tuple[s.Focus, float]:
    fit = options(doc, "CTF")
    expect(
        fit,
        PixelSize=run.pitch,
        Voltage=300,
        Cs=2.7,
        Cc=2.7,
        Amplitude=run.amplitude,
        Scale=1,
        BeamTilt="0,0",
        BeamTilt2="1,0,1",
        ZernikeCoeffsOdd="",
        ZernikeCoeffsEven="",
        Bfactor=0,
        BfactorAngle=0,
        BfactorDelta=0,
        Thickness=0,
        PixelSizeAngle=0,
        PixelSizeDeltaPercent=0,
        Distortion="1, 0, 0, 1",
    )
    mean = number(fit.get("Defocus"))
    diff = number(fit.get("DefocusDelta"))
    direction = number(fit.get("DefocusAngle"))
    phase = number(fit.get("PhaseShift"))
    resolution = number(doc.get("CTFResolutionEstimate"))
    require(
        0.5 <= mean <= run.defocus_max
        and abs(diff) < 2 * mean
        and (run.phase or phase == 0)
        and 2 * run.pitch - 0.051 <= resolution
        and abs(grid(doc, "CTF")[0] - mean) <= 1.1e-6
        and abs(grid(doc, "CTFPhase")[0] - phase) <= 1.1e-6
        and grid(doc, "CTFDoming")
        == grid(doc, "CTFDefocusDelta")
        == grid(doc, "CTFDefocusAngle")
        == (0.0,),
        "global CTF parameters disagree with fit or phase grid",
    )
    power = child(doc, "PS1D").text or ""
    curve = np.asarray(
        [[number(v) for v in point.split("|")] for point in power.split(";")]
    )
    require(
        curve.shape == (run.window // 2, 2)
        and np.ptp(curve[:, 1]) > 0
        and np.allclose(
            curve[:, 0], np.arange(run.window // 2) / run.window, rtol=0, atol=1e-7
        ),
        "invalid Warp radial spectrum",
    )
    # Positive underfocus in µm, signed difference and phase in units of π.
    return s.Focus(
        u_A=(mean + abs(diff) / 2) * 1e4,
        v_A=(mean - abs(diff) / 2) * 1e4,
        azimuth_deg=(direction + (90.0 if diff < 0 else 0.0)) % 180.0,
        phase_rad=math.pi * phase,
        gradient_A_per_A=None,
        evidence=run.archive,
    ), resolution


def summary(doc: ET.Element, item: Record, fit: bool) -> None:
    """Compare the rounded per-image dashboard values with the full XML fit."""
    fields(item, Junk=None, Particles=None)
    if not fit:
        fields(
            item,
            Motion=number(doc.get("MeanFrameMovement")),
            Defocus=1.0,
            Phase=0.0,
            Resolution=None,
            AstigX=0.0,
            AstigY=0.0,
        )
        expect(doc.attrib, CTFResolutionEstimate=0)
        return
    fields(item, Motion=None, Resolution=number(doc.get("CTFResolutionEstimate")))
    expect(doc.attrib, MeanFrameMovement=0)
    conf = options(doc, "CTF")
    delta = number(conf.get("DefocusDelta"))
    azimuth = math.radians(2 * number(conf.get("DefocusAngle")))
    expected = {
        "Defocus": number(conf.get("Defocus")),
        "Phase": number(conf.get("PhaseShift")),
        "AstigX": delta * math.cos(azimuth),
        "AstigY": delta * math.sin(azimuth),
    }
    for field, ref in expected.items():
        value = item.get(field)
        digits = 2 if field == "Phase" else 4
        # Movie.GetMiniJson rounds in single precision. Allow half a unit of
        # the final place, plus float32 error at an exact rounding boundary.
        require(
            type(value) in (int, float)
            and value == round(number(value), digits)
            and abs(number(value) - ref) <= 0.5 * 10 ** (-digits) + 1e-6,
            f"published Warp {field} differs from fitted CTF",
        )
