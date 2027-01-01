"""Exact pixel and physical checks using manually packed MRC2014 fixtures."""

import hashlib
import itertools
import struct

import numpy as np
import pytest
from sensor_fixtures import SCALARS, mrc, ramp

from wedgetomo import mrc2014


@pytest.mark.parametrize("order", ["<", ">"])
@pytest.mark.parametrize("mode", SCALARS)
def test_stream_all_modes_and_endian(tmp_path, monkeypatch, order, mode):
    pixels = ramp(mode)
    path = mrc(tmp_path / "raw.mrc", pixels, mode, order=order)
    raw = path.read_bytes()
    monkeypatch.setattr(mrc2014, "BAND", 63)
    with path.open("rb") as f:
        h = mrc2014.read_header(f, "movie")
        assert h.dimensions_crs == h.shape_xyz == (7, 5, 3)
        assert h.first_xyz_A == (0.0, 0.0, 0.0) and h.pitch_xyz_A == (2.0, 3.5, 4.0)
        assert h.version == 20141 and h.mode == mode and h.byte_order == order
        for i, expected in enumerate(pixels):
            slices = list(h.bands(f, i))
            assert [r for r, _ in slices] == list(
                range(0, 5, 63 // (7 * pixels.itemsize))
            )
            assert b"".join(a.tobytes() for _, a in slices) == expected.tobytes()
        with pytest.raises(ValueError, match="depth"):
            h.physical((0.0, 0.0, 0.0))
        with pytest.raises(ValueError, match="section"):
            list(h.bands(f, 3))
    assert path.read_bytes() == raw


@pytest.mark.parametrize("axes", list(itertools.permutations((1, 2, 3))))
@pytest.mark.parametrize("starts", [(0, 0, 0), (-3, 5, -1)])
def test_volume_physical_lattice(tmp_path, axes, starts):
    origin = (11.0, -4.0, 3.0) if starts == (0, 0, 0) else (0.0, 0.0, 0.0)
    file = mrc(
        tmp_path / "map.mrc",
        ramp(2),
        2,
        axes=axes,
        starts=starts,
        origin=origin,
        volume=True,
    )
    with file.open("rb") as f:
        h = mrc2014.read_header(f, "volume")
        with pytest.raises(ValueError, match="image sections"):
            mrc2014.read_header(f, "views")
    crs_to_xyz = np.eye(3)[:, np.array(axes) - 1]
    assert (crs_to_xyz @ [7, 5, 3]).tolist() == list(h.shape_xyz)
    assert h.starts_crs == starts and h.origin_xyz_A == origin
    for point in ((0.0, 0.0, 0.0), (6.0, 4.0, 2.0), (0.5, 1.125, 1.75)):
        want = origin + np.array([2.0, 3.5, 4.0]) * (
            crs_to_xyz @ (np.array(point) + starts)
        )
        assert h.physical(point) == pytest.approx(tuple(want), abs=1e-10, rel=0)
    with pytest.raises(ValueError, match="outside"):
        h.physical((1.0, 2.0, 2.00001))


def test_section_associations_and_serialem(tmp_path):
    ext = struct.pack("<3h", 1550, -3079, 0) + bytes(1018)
    p = mrc(tmp_path / "corrected.mrc", ramp(1), 1, extension=ext, axes=(2, 1, 3))
    with p.open("rb") as stream:
        result = mrc2014.read_header(stream, "views")
        assert result.shape_xyz == (5, 7, 3) and result.offset == 2048
        assert result.extended.sha256 == hashlib.sha256(ext).hexdigest()
        assert result.extended.section_tilts_deg == (15.5, -30.79, 0.0)
        assert next(result.bands(stream, 2))[1].tobytes() == ramp(1)[2].tobytes()
    raw = bytearray(p.read_bytes())
    raw[130:132] = struct.pack("<h", 31)
    p.write_bytes(raw)
    with p.open("rb") as stream, pytest.raises(ValueError, match="SerialEM"):
        mrc2014.read_header(stream, "views")


@pytest.mark.parametrize(
    "offset,fmt,wrong",
    [
        (12, "i", 4),
        (16, "i", 123),
        (28, "i", 0),
        (40, "f", float("nan")),
        (52, "f", 91),
        (64, "i", 3),
        (72, "i", 0),
        (92, "i", 4),
        (104, "4s", b"FEI1"),
        (108, "i", 20240),
        (196, "f", float("inf")),
        (208, "4s", b"ID  "),
        (212, "4s", b"????"),
        (220, "i", 11),
    ],
)
def test_ambiguous_or_invalid_header(tmp_path, offset, fmt, wrong):
    p = mrc(tmp_path / "raw.mrc", ramp(2), 2, origin=(1.0, 2.0, 3.0))
    data = bytearray(p.read_bytes())
    struct.pack_into("<" + fmt, data, offset, wrong)
    p.write_bytes(data)
    with p.open("rb") as f, pytest.raises(ValueError):
        mrc2014.read_header(f, "views")


def test_missing_planes_byte_sign_and_nonfinite(tmp_path):
    p = mrc(tmp_path / "detector.mrc", ramp(0), 0)
    data = bytearray(p.read_bytes())
    for flags in (0, 17):
        struct.pack_into("<4sI", data, 152, b"IMOD", flags)
        p.write_bytes(data)
        with p.open("rb") as f, pytest.raises(ValueError, match="unsigned or packed"):
            mrc2014.read_header(f, "movie")
    struct.pack_into("<I", data, 156, 1)
    p.write_bytes(data)
    with p.open("rb") as f:
        assert mrc2014.read_header(f, "movie").imod_flags == 1
    for bad in (data[:-1], data + b"\0"):
        p.write_bytes(bad)
        with p.open("rb") as f, pytest.raises(ValueError, match="MRC bytes"):
            mrc2014.read_header(f, "movie")
    for mode in (2, 12):
        values = ramp(mode)
        values[-1, -1, -1] = np.nan
        mrc(p, values, mode)
        with p.open("rb") as f, pytest.raises(ValueError, match="nonfinite"):
            list(mrc2014.read_header(f, "movie").bands(f, 2))
