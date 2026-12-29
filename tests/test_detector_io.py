"""Independent LZW, Falcon event-stream and bounded decoder controls."""

import hashlib
import struct

import mrcfile
import numpy as np
import pytest
from entry_fixtures import XY, document, frame, write

from wedgetomo import falcon, intake, metadata, pixelio, storage


def codecs():
    pytest.importorskip("imagecodecs")
    return pytest.importorskip("tifffile")


@pytest.mark.parametrize("big,predictor", [(False, True), (True, False), (True, True)])
def test_lzw_roundtrip_values_and_stored_orientation(tmp_path, big, predictor):
    tf = codecs()
    images = np.stack([frame(i, t) for i, t in [(0, 0), (2, 1), (1, 2)]])
    images[0, 0, :4] = [0, 255, 256, 65535]
    path = tmp_path / "movie.tif"
    tf.imwrite(
        path,
        images,
        bigtiff=big,
        compression="lzw",
        photometric="minisblack",
        predictor=predictor,
        rowsperstrip=2,
        metadata=None,
    )
    with path.open("rb") as f:
        result = np.stack(list(pixelio.tiff_planes(f, XY, 3)))
    assert result.dtype == images.dtype and np.array_equal(images, result)


def test_lzw_width_transition():
    ic = pytest.importorskip("imagecodecs")
    literal = bytes(i % 256 for i in range(1790))
    symbols = [(256, 9)] + [
        (value, 9 if i < 254 else 10 if i < 766 else 11)
        for i, value in enumerate(literal)
    ]

    def stream(end_bits):
        bits = "".join(f"{n:0{w}b}" for n, w in [*symbols, (257, end_bits)])
        bits += "0" * (-len(bits) % 8)
        return int(bits, 2).to_bytes(len(bits) // 8, "big")

    old, new = stream(11), stream(12)
    assert old != new and len(old) == len(new)
    assert pixelio._end_code(old) == new
    assert pixelio._end_code(new) == new
    assert ic.lzw_decode(new) == literal
    # A clear halfway through the data changes the code width schedule.
    symbols[105] = (256, 9)
    assert pixelio._end_code(stream(11)) == stream(11)


@pytest.mark.parametrize(
    "case", ["short", "wrong-end", "wrong-count", "type", "orientation", "missing-ifd"]
)
def test_tiff_incomplete_or_unsupported(project, tmp_path, case):
    tf = codecs()
    root = tmp_path / "source"
    doc = document(root, tiff=True)
    item = doc["source"]["movies"][1]
    path = root / item["file"]["path"]
    with tf.TiffFile(path) as t:
        last = t.pages[-1]
        pos = last.dataoffsets[-1] + last.databytecounts[-1] - 1
        ifd = t.pages[0].offset
    raw = bytearray(path.read_bytes())
    if case == "short":
        raw = raw[: pos - 3]
    elif case == "wrong-end":
        raw[pos - 1] ^= 1
    elif case == "wrong-count":
        item["frames"] = 2
    elif case == "type":
        raw[:2] = b"MM"
    elif case == "missing-ifd":
        count = int.from_bytes(raw[ifd : ifd + 2], "little")
        struct.pack_into("<I", raw, ifd + 2 + 12 * count, 0)
    elif case == "orientation":
        tf.imwrite(
            path,
            np.stack([frame(0, t) for t in range(3)]),
            photometric="minisblack",
            compression="lzw",
            extratags=[(274, 3, 1, 2, False)],
            metadata=None,
        )
        raw = bytearray(path.read_bytes())
    path.write_bytes(raw)
    item["file"]["sha256"] = hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError):
        intake.preview(project, write(root, doc))


def field(name, text, unit=None):
    dims = f' unit="{unit}"' if unit else ""
    return f'<item name="{name}"{dims}>{text}</item>'


def metadata_xml(items):
    return (
        "<metadata>" + "".join(field(*item) for item in items) + "</metadata>"
    ).encode()


def encode_eer(hits):
    """LSB-first empty runs and independent detector indices, no codec encoder."""
    payload = bits = position = 0
    for index in [*hits, 4096**2]:
        q, r = divmod(index - position, 127)
        if q:
            payload |= ((1 << (7 * q)) - 1) << bits
            bits += 7 * q
        if index < 4096**2 or r:
            payload |= r << bits
            bits += 7
        if index < 4096**2:
            payload |= 11 << bits
            bits += 4
        position = index + 1
    return payload.to_bytes(16 * ((bits + 127) // 128), "little")


HITS = ((1, 127, 129, 4097, 4181), (14, 1029), (37, 8179, 6 * 4096 + 22))


def eer_file(path, case="ok"):
    movie = bytearray(struct.pack("<8sQ", b"II+\0\x08\0\0\0", 16))

    def stamp(i):
        return f"2026-08-01T00:00:0{i}+00:00"

    main = metadata_xml(
        [
            ("cameraName", "EF-Falcon"),
            ("commercialName", "Falcon 4"),
            ("numberOfFrames", "3"),
            ("acquisitionID", "test"),
            ("sensorImageHeight", "4096", "pixel"),
            ("sensorImageWidth", "4096", "pixel"),
            ("sensorPixelSize.height", 1.4e-05, "m"),
            ("sensorPixelSize.width", 1.4e-05, "m"),
            ("eerGainReference", "historical/calibration.gain"),
            ("timestamp", stamp(0)),
            ("exposureTime", 3.0, "s"),
            ("meanDoseRate", 1.25, "e/pixel/s"),
            ("totalDose", 3.75, "e/pixel"),
        ]
    )
    for i, hits in enumerate(HITS):
        frame_xml = metadata_xml(
            [
                ("frameID", 1 if i == 0 and case == "reordered" else i),
                ("decompressionAlgorithmVersion", "V1"),
                ("nrOfSubPixelPerDirection", "2"),
                ("orientation", "2"),
                ("pixelFormat", "EerEncoding"),
                ("rleCodeLength", "7"),
                ("timestamp", stamp(i + 1) if case != "stamp" else stamp(1)),
                ("dose", len(hits) / 4096**2 if case != "dose" else 0.001, "e/pixel"),
            ]
        )
        strip = encode_eer(hits)
        if case == "short-coded" and i == 2:
            strip = strip[:-16]
        if case == "tail" and i == 2:
            strip = strip[:-1] + b"\x80"
        offset = len(movie) + 16 + 20 * (10 if i == 0 else 9)
        payload = bytearray()
        tags = [
            (256, 4, 1, 4096),
            (257, 4, 1, 4096),
            (259, 3, 1, 65000 if case == "compression" else 65001),
            (262, 3, 1, 1),
            (273, 16, 1, offset),
            (274, 3, 1, 1 if case == "orientation" else 2),
            (278, 4, 1, 4096),
            (279, 16, 1, len(strip)),
        ]
        payload += strip
        for tag, value in ([(65001, main)] if not i else []) + [(65002, frame_xml)]:
            tags.append((tag, 7, len(value), offset + len(payload)))
            payload += value
        movie += struct.pack("<Q", len(tags))
        movie += b"".join(struct.pack("<HHQQ", *tag) for tag in tags)
        movie += struct.pack("<Q", offset + len(payload) if i < 2 else 0)
        movie += payload
    if case == "truncated":
        movie.pop()
    if case == "extra":
        movie += b"\x00" * 16
    path.write_bytes(movie)
    return {
        "format": "wedge.intake/1",
        "series": "single",
        "source": {
            "kind": "eer",
            "encoding": "falcon4-65001-native",
            "file": {"path": path.name, "sha256": hashlib.sha256(movie).hexdigest()},
            "expected_frames": 3,
            "group_size": 2,
            "pitch_A": 0.5,
            "sampling_note": "detector test",
            "nominal_e_A2": 12.5,
            "allocation": "uniform-header",
        },
    }


@pytest.mark.parametrize(
    "case", ["compression", "orientation", "reordered", "stamp", "truncated", "extra"]
)
def test_unsupported_eer_structure(tmp_path, case):
    file = tmp_path / "frames.eer"
    eer_file(file, case)
    with file.open("rb") as f, pytest.raises(ValueError):
        falcon.layout(f, 3)


@pytest.mark.parametrize("case", ["short-coded", "tail", "dose"])
def test_malformed_frame_cannot_produce_a_valid_tail(tmp_path, case):
    codecs()
    file = tmp_path / "frames.eer"
    eer_file(file, case)
    with file.open("rb") as f, pytest.raises(ValueError):
        falcon.render(f, tmp_path / "counts.mrc", 3, 2, 0.5, 12.5, "none")


def test_eer_counts_doses_membership_and_snapshot(project, tmp_path):
    codecs()
    filename = tmp_path / "source.eer"
    doc = eer_file(filename)
    manifest = write(tmp_path, doc)
    preview = intake.preview(project, manifest)
    assert preview["ordered_ids"] == []
    result = intake.ingest(project, manifest, expected=preview["receipt"])
    assert result["state"] == "succeeded", result
    with storage.transaction(project, reading=True) as db:
        data = metadata.load(db, result["revision"])
        member = data.members["single"]
    assert (
        member.stage == "context"
        and not member.views
        and not member.stack
        and not member.gain
    )
    outputs = project / result["folder"] / "attempt-001/outputs"
    assert not (outputs / "movie.eer").exists()
    histogram = 1024 + 2 * 4096**2 * 2
    assert preview["storage"]["browsing_asset_bytes"] == histogram
    assert (
        preview["storage"]["total_asset_bytes"]
        == filename.stat().st_size + 2 * histogram
    )
    assert (outputs / "counts.mrc").stat().st_size == histogram
    assert (
        storage.digest(outputs / "counts.mrc")
        == member.resources()["counts.mrc"].sha256
    )
    info = member.acquisition.readout
    assert info.nominal_e_A2 == 12.5 and info.header.total_e_pixel == 3.75
    assert [(g.start, g.stop, g.events, g.allocated_e_A2) for g in info.groups] == [
        (0, 2, 7, 10.0),
        (2, 3, 3, 5.0),
    ]
    assert [f.events for f in info.frames] == [5, 2, 3]
    with mrcfile.mmap(project / member.resources()[info.histogram].path) as stack:
        assert stack.data.shape == (2, 4096, 4096)
        for image, expected in zip(
            stack.data, [*([list(HITS[0]) + list(HITS[1])]), HITS[2]], strict=True
        ):
            assert np.array_equal(np.flatnonzero(image), sorted(expected))
            assert int(image.sum()) == len(expected)


def test_misplaced_hit_with_correct_tail_count_and_dose():
    positions = (10, 32, 450, 4096**2 - 1)
    raw = encode_eer(positions)
    raster = np.zeros((4096, 4096), dtype=bool)
    raster.ravel()[list(positions)] = True
    assert falcon.check_coverage(raw, raster) == len(positions)
    raster.ravel()[32:34] = (False, True)
    with pytest.raises(ValueError, match="detector addresses"):
        falcon.check_coverage(raw, raster)


@pytest.mark.parametrize("tail", [b"\x01\x01", b"\x34\x51\xff\x01\x01", b"\0\0"])
def test_lzw_trailing_stream_after_genuine_end(project, tmp_path, tail):
    tf = codecs()
    root = tmp_path / "movie"
    doc = document(root, tiff=True)
    info = doc["source"]["movies"][0]["file"]
    path = root / info["path"]
    with tf.TiffFile(path) as t:
        last = t.pages[-1]
        tag = last.tags[279]
        assert tag.dtype in (3, 4)
        fmt = "<H" if tag.dtype == 3 else "<I"
        offset = tag.valueoffset + struct.calcsize(fmt) * (len(last.databytecounts) - 1)
        count = last.databytecounts[-1]
        assert last.dataoffsets[-1] + count == path.stat().st_size
    raw = bytearray(path.read_bytes()) + tail
    struct.pack_into(fmt, raw, offset, count + len(tail))
    path.write_bytes(raw)
    info["sha256"] = hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError, match="trailing LZW"):
        intake.preview(project, write(root, doc))


def test_lzw_reset_and_many_width_transitions():
    codec = pytest.importorskip("imagecodecs")
    rng = np.random.default_rng(41911)
    for size in (16, 96, 900, 9000, 65535):
        values = rng.bytes(size)
        encoded = codec.lzw_encode(values)
        assert codec.lzw_decode(pixelio._strip(encoded)) == values
        with pytest.raises(ValueError):
            pixelio._strip(encoded + b"\x20\x20")
