"""IFD, strip and detector-coordinate controls across the supported TIFF encodings."""

import itertools
import struct

import numpy as np
import pytest

from wedgetomo import tiff_raster


@pytest.fixture
def tf():
    pytest.importorskip("imagecodecs")
    return pytest.importorskip("tifffile")


@pytest.mark.parametrize(
    "big,order,bits,coding",
    tuple(
        itertools.product(
            (False, True), ("<", ">"), (8, 16), ("none", "lzw", "predictor")
        )
    ),
)
def test_unequal_planes_and_strips(tmp_path, tf, big, order, bits, coding):
    path = tmp_path / "movie.tif"
    t, y, x = np.indices((4, 7, 13))
    frames = ((101 * t + 173 * y + 67 * x + 137 * x * y) % (1 << bits)).astype(
        f"u{bits // 8}"
    )
    frames[0, 0, :3] = [0, (1 << bits) - 1, 7]
    tf.imwrite(
        path,
        frames,
        metadata=None,
        photometric="minisblack",
        bigtiff=big,
        byteorder=order,
        compression="lzw" if coding != "none" else None,
        predictor=coding == "predictor",
        rowsperstrip=3,
    )
    raw = path.read_bytes()
    with path.open("rb") as stream:
        layout = tiff_raster.read_header(stream, 4)
        h = layout.header
        assert h.xy == (13, 7) and h.strips_per_frame == (3,) * 4
        assert (h.bigtiff, h.byte_order, h.scalar) == (big, order, f"u{bits // 8}")
        for i, expected in enumerate(frames):
            parts = list(layout.bands(stream, i))
            assert [r for r, _ in parts] == [0, 3, 6]
            result = b"".join(b.tobytes() for _, b in parts)
            assert result == expected.astype(f"<u{bits // 8}").tobytes()
            assert result != expected.T.tobytes() and result != expected[::-1].tobytes()
        with pytest.raises(ValueError):
            list(layout.bands(stream, 4))
    assert raw == path.read_bytes()


@pytest.mark.parametrize("orientation", [1, 2])
def test_floating_gain_preserves_stored_orientation(tmp_path, tf, orientation):
    path = tmp_path / "sensor.gain"
    values = np.arange(35, dtype="f4").reshape(5, 7) * 0.125
    tf.imwrite(
        path,
        values,
        metadata=None,
        photometric="minisblack",
        extratags=[(274, 3, 1, orientation, False)],
        compression="lzw",
    )
    with path.open("rb") as stream:
        layout = tiff_raster.read_header(stream, 1, gain=True)
        assert layout.header.orientation == orientation
        assert np.array_equal(next(layout.bands(stream, 0))[1], values)
        with pytest.raises(ValueError):
            tiff_raster.read_header(stream, 1)


@pytest.mark.parametrize(
    "case",
    [
        "rgb",
        "signed",
        "real",
        "oriented",
        "tiled",
        "vary",
        "mixed",
        "wrong-total",
        "loop",
        "truncated",
        "overlap",
        "short-strip",
    ],
)
def test_ambiguous_and_incomplete_reads(tmp_path, tf, case):
    p = tmp_path / "bad.tif"
    frames = np.arange(3 * 16 * 32, dtype="u2").reshape(3, 16, 32)
    if case == "rgb":
        tf.imwrite(p, np.moveaxis(frames, 0, -1), photometric="rgb", metadata=None)
    elif case in ("vary", "mixed"):
        with tf.TiffWriter(p) as f:
            for i, page in enumerate(frames):
                f.write(
                    page[:-1] if i == 1 and case == "vary" else page,
                    photometric="minisblack",
                    metadata=None,
                    compression="lzw" if i == 2 and case == "mixed" else None,
                )
    else:
        a = frames.astype({"signed": "i2", "real": "f4"}.get(case, "u2"))
        tf.imwrite(
            p,
            a,
            photometric="minisblack",
            metadata=None,
            tile=(16, 16) if case == "tiled" else None,
            byteorder="<",
            extratags=[(274, 3, 1, 3, False)] if case == "oriented" else [],
        )
    if case in ("loop", "overlap", "truncated", "short-strip"):
        data = bytearray(p.read_bytes())
        with tf.TiffFile(p) as f:
            first, last = f.pages[0], f.pages[2]
            if case == "loop":
                link = last.offset + 2 + 12 * len(last.tags)
                struct.pack_into("<I", data, link, first.offset)
            elif case == "overlap":
                struct.pack_into(
                    "<I", data, last.tags[273].valueoffset, first.dataoffsets[0]
                )
            elif case == "short-strip":
                struct.pack_into(
                    "<I", data, last.tags[279].valueoffset, last.databytecounts[0] - 2
                )
            else:
                data = data[: last.dataoffsets[0] + last.databytecounts[0] - 1]
        p.write_bytes(data)
    with p.open("rb") as stream, pytest.raises(ValueError):
        tiff_raster.read_header(stream, 2 if case == "wrong-total" else 3)
