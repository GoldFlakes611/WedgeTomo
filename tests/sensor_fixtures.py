"""Hand-written asymmetrical MRC and Falcon files independent of WedgeTomo."""

import hashlib
import struct
import xml.etree.ElementTree as ET

import numpy as np

SCALARS = {0: "i1", 1: "i2", 2: "f4", 6: "u2", 12: "f2"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def ramp(mode, shape=(3, 5, 7)):
    z, y, x = np.indices(shape)
    values = (z * 19 + y * 5 + x * 3) % 100
    if mode == 6:
        values[0, 0, :3] = (0, 32768, 65535)
    elif mode in (0, 1):
        values -= 40
        limit = 2 ** (7 if mode == 0 else 15)
        values[0, 0, :3] = (-limit, 0, limit - 1)
    else:
        values = (values - 42) / 8.0
        values[0, 0, :3] = (-65504.0, 0.00006103515625, 65504.0)
    return values.astype("<" + SCALARS[mode])


def mrc(
    path,
    values,
    mode,
    *,
    order="<",
    axes=(1, 2, 3),
    pitch=(2.0, 3.5, 4.0),
    starts=(0, 0, 0),
    origin=(0, 0, 0),
    volume=False,
    extension=b"",
):
    nz, ny, nx = values.shape
    header = bytearray(1024)
    grid = [(nx, ny, nz)[axes.index(k)] for k in (1, 2, 3)]
    if not volume:
        grid[2] = 1
    cell = [n * a for n, a in zip(grid, pitch, strict=True)]

    def put(offset, fmt, *items):
        struct.pack_into(order + fmt, header, offset, *items)

    put(0, "10i", nx, ny, nz, mode, *starts, *grid)
    put(40, "6f3i", *cell, 90, 90, 90, *axes)
    put(76, "3f", values.min(), values.max(), values.mean(dtype=np.float64))
    put(88, "2i", int(volume), len(extension))
    if extension:
        header[104:108] = b"SERI"
        put(128, "2h", 2, 1)
    put(108, "i", 20141)
    put(196, "3f", *origin)
    header[208:216] = b"MAP " + (b"DD" if order == "<" else b"\x11\x11") + b"\0\0"
    put(216, "f", values.std(dtype=np.float64))
    path.write_bytes(
        header + extension + values.astype(order + SCALARS[mode]).tobytes()
    )
    return path


# Include the first and final native pixels, a row boundary, adjacent hits, a
# frame with no detections and repeated addresses on distinct readouts.
HITS = (
    tuple((i * 257, i) for i in range(16)) + ((4095, 10), (4096, 11), (4097, 2)),
    ((126, 13), (254, 1), (381, 14), (4096, 11), (4096**2 - 1, 7)),
    (),
    ((7, 0), (8, 0), (4096 * 1536 + 7, 13), (4096**2 - 2, 15)),
    ((0, 1), (1, 8), (126, 12), (4096, 6), (4096**2 - 1, 7)),
)


def render(events, factor):
    """Signed two-bit detector offsets and zero-based, increasing XY indices."""
    signed = (0, 1, -2, -1)
    for index, code in events:
        y, x = divmod(index, 4096)
        j, i = divmod(code, 4)
        yield (
            (4 * x + 2 + signed[i]) * factor // 4,
            (4 * y + 2 + signed[j]) * factor // 4,
        )


def _strip(events):
    fields = []
    pos = 0
    for index, code in (*events, (4096**2, None)):
        gap = index - pos
        assert gap >= 0
        q, r = divmod(gap, 127)
        fields.append("1" * (7 * q))
        if r or code is not None:
            fields.append(f"{r:07b}"[::-1])
        if code is not None:
            fields.append(f"{code:04b}"[::-1])
        pos = index + 1
    bits = "".join(fields)
    return int(bits[::-1], 2).to_bytes(16 * ((len(bits) + 127) // 128), "little")


def _meta(**kwargs):
    root = ET.Element("metadata")
    for name, value in kwargs.items():
        item = ET.SubElement(root, "item", name=name)
        if isinstance(value, tuple):
            value, unit = value
            item.set("unit", unit)
        item.text = str(value)
    return ET.tostring(root, encoding="utf-8")


def falcon(
    path, frames=HITS, *, compression=65001, damaged=None, gain="calibration.gain"
):
    def stamp(i):
        return f"2026-01-01T00:00:{i:02d}+00:00"

    header = _meta(
        cameraName="EF-Falcon",
        commercialName="Falcon 4",
        numberOfFrames=len(frames),
        acquisitionID="asymmetric",
        sensorImageHeight=(4096, "pixel"),
        sensorImageWidth=(4096, "pixel"),
        eerGainReference="recorded/" + gain,
        timestamp=stamp(0),
        exposureTime=(2, "s"),
        meanDoseRate=(1.25, "e/pixel/s"),
        totalDose=(2.5, "e/pixel"),
        **{"sensorPixelSize." + axis: (14e-6, "m") for axis in ("height", "width")},
    )
    payload = bytearray(b"II+\0\x08\0\0\0" + struct.pack("<Q", 16))
    for i, events in enumerate(frames):
        strip = _strip(events)
        if damaged == i:
            strip = strip[:-16]
        info = _meta(
            frameID=i,
            decompressionAlgorithmVersion="V1",
            nrOfSubPixelPerDirection=2,
            orientation=2,
            pixelFormat="EerEncoding",
            rleCodeLength=7,
            timestamp=stamp(i + 1),
            dose=(len(events) / 4096**2, "e/pixel"),
        )
        base = len(payload) + 16 + 20 * (10 if i == 0 else 9)
        tags = [
            (256, 4, 1, 4096),
            (257, 4, 1, 4096),
            (259, 3, 1, compression),
            (262, 3, 1, 1),
            (273, 16, 1, base),
            (274, 3, 1, 2),
            (278, 4, 1, 4096),
            (279, 16, 1, len(strip)),
        ]
        if i == 0:
            tags.append((65001, 7, len(header), base + len(strip)))
            strip += header
        tags.append((65002, 7, len(info), base + len(strip)))
        strip += info
        payload += struct.pack("<Q", len(tags))
        for tag in tags:
            payload += struct.pack("<HHQQ", *tag)
        payload += struct.pack("<Q", base + len(strip) if i + 1 < len(frames) else 0)
        payload += strip
    path.write_bytes(payload)
    return path


def asset(path):
    with path.open("rb") as stream:
        return dict(
            path=path.name, sha256=hashlib.file_digest(stream, "sha256").hexdigest()
        )


def spec(path, **kwargs):
    return dict(format="wedge.detector/1", file=asset(path), **kwargs)


def eer_spec(path, **kwargs):
    return spec(
        path,
        role="events",
        encoding="falcon4-65001",
        frames=5,
        sampling=dict(angpix=1.6, origin="supplied", evidence="synthetic detector"),
        selection=dict(grouping=dict(method="fixed", frames=5), **kwargs),
    )
