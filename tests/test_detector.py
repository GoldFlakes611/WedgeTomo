"""Validate the physical detector contract independently of Pillow's display mode."""

import struct
from pathlib import Path

import mrcfile
import numpy as np
import pytest
from PIL import Image

from wedgetomo import acquisition, maps, tiff


def pages(out: Path, fault: str = "") -> None:
    """Small independent classic TIFF writer. Tamper with only the last page."""
    ifds = bytearray(b"II*\x00\x08\x00\x00\x00")
    first = 0
    for frame in (0, 1):
        case = fault if frame else ""
        fields = {
            256: 9,
            257: 7,
            258: 8,
            259: 1,
            262: 1,
            266: 1,
            273: 0,
            274: 1,
            277: 1,
            278: 7,
            279: 63,
            282: 0,
            283: 0,
            284: 1,
            296: 3,
            317: 1,
            339: 1,
        }
        pos = len(ifds)
        pointers = pos + 2 + 12 * len(fields) + 4
        start = pointers + 16
        if not frame:
            first = start
        fields.update({273: start, 282: pointers, 283: pointers + 8})
        mutation = {
            "signed": (339, 2),
            "packed4": (258, 4),
            "packed2": (258, 2),
            "rows": (278, 3),
            "zero": (278, 0),
            "short": (279, 49),
            "extra": (279, 64),
            "planar": (284, 7),
            "predictor": (317, 2),
            "header": (273, 5),
            "alias": (273, first),
            "ifd": (273, pos),
            "rational": (273, pointers),
            "bits": (266, 2),
            "orientation": (274, 4),
            "samples": (277, 2),
            "reduced": (254, 1),
        }
        if case in mutation:
            tag, value = mutation[case]
            if case == "reduced":
                del fields[266]
            fields[tag] = value
        ifds += struct.pack("<H", len(fields))
        for tag, val in sorted(fields.items()):
            kind = (
                4 if tag in (256, 257, 273, 278, 279) else 5 if tag in (282, 283) else 3
            )
            if case == "format-type" and tag == 339:
                kind = 4
            if case == "duplicate" and tag == 339:
                tag = 317
            ifds += struct.pack("<HHII", tag, kind, 1, val)
        after = pos if case == "cycle" else (start + 64 if not frame else 0)
        ifds += struct.pack(
            "<IIIII",
            after,
            39999964,
            1,
            39999930 if case == "anisotropic" else 40000000,
            1,
        )
        ifds += bytes(range(80 + frame, 144 + frame))
    out.write_bytes(ifds)


def test_decoder_accepts_distinct_uncompressed_and_lzw_pages(tmp_path):
    p = tmp_path / "frames.tif"
    pages(p)
    acquisition._decode(p, (9, 7), 2, 2.5)
    with Image.open(p) as f:
        a = f.copy()
        f.seek(1)
        b = f.copy()
    a.save(p, save_all=True, append_images=[b], compression="tiff_lzw")
    acquisition._decode(p, (9, 7), 2, 2.5)
    with pytest.raises(ValueError, match="frame count"):
        tiff.directories(p, 1)


@pytest.mark.parametrize(
    "fault",
    [
        "signed",
        "packed4",
        "packed2",
        "rows",
        "zero",
        "short",
        "extra",
        "planar",
        "predictor",
        "header",
        "alias",
        "ifd",
        "rational",
        "cycle",
        "anisotropic",
        "bits",
        "orientation",
        "samples",
        "reduced",
        "format-type",
        "duplicate",
    ],
)
def test_last_page_cannot_reinterpret_detector_storage(tmp_path, fault):
    p = tmp_path / "frames.tif"
    pages(p, fault)
    original = p.read_bytes()
    with pytest.raises((OSError, ValueError)):
        acquisition._decode(p, (9, 7), 2, 2.5)
    assert p.read_bytes() == original


def test_lzw_frames_cannot_point_into_another_page(tmp_path):
    p = tmp_path / "frames.tif"
    a = Image.new("L", (9, 7), color=18)
    a.save(p, save_all=True, append_images=[a.copy()], compression="tiff_lzw")
    data = bytearray(p.read_bytes())
    pos = struct.unpack_from("<I", data, 4)[0]
    offsets = []
    for _ in range(2):
        n = struct.unpack_from("<H", data, pos)[0]
        entries = [pos + 2 + 12 * k for k in range(n)]
        idx = next(i for i in entries if struct.unpack_from("<H", data, i)[0] == 273)
        offsets.append(idx + 8)
        pos = struct.unpack_from("<I", data, pos + 2 + 12 * n)[0]
    data[offsets[1] : offsets[1] + 4] = data[offsets[0] : offsets[0] + 4]
    p.write_bytes(data)
    with pytest.raises(ValueError, match="overlapping"):
        acquisition._decode(p, (9, 7), 2, 2.5)


@pytest.mark.parametrize("pitch", [None, 2.5])
@pytest.mark.parametrize("mask", [False, True])
def test_supplied_sampling_does_not_reduce_anisotropy(tmp_path, pitch, mask):
    p = tmp_path / "bad.mrc"
    with mrcfile.new(
        p, data=(np.arange(9 * 8 * 7) % 2).reshape(7, 8, 9).astype("<f4")
    ) as f:
        f.voxel_size = (2.5000023, 2.4999979, 2.5)
    with pytest.raises(ValueError, match="anisotropic"):
        maps.inspect(p, mask=mask, angpix=pitch)
