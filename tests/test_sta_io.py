"""I/O observations on disposable intermediate images."""

import hashlib

import pytest

from wedgetomo import sta_io, storage


def test_reuse_within_one_validation_and_invalidate_after_change(tmp_path, monkeypatch):
    source = tmp_path / "a"
    body = b"1234" * sta_io.BLOCK
    source.write_bytes(body)
    expected = hashlib.sha256(body).hexdigest()
    target = tmp_path / "b"
    monkeypatch.setenv("WEDGE_STA_READ_MIB_S", "160")
    with sta_io.validation() as effort:
        assert sta_io.verify(source, lambda: None) == expected
        assert storage.digest(source) == expected
        sta_io.move(source, target, expected)
        assert storage.digest(target) == expected
        assert effort.bytes_read == len(body)
        assert effort.reused == 2 * len(body)
        target.write_bytes(body[::-1])
        assert storage.digest(target) != expected
        assert effort.bytes_read == 2 * len(body)
    with sta_io.validation() as next_job:
        assert storage.digest(target) != expected
        assert next_job.bytes_read == len(body)
    assert storage.digest_reader.get() is None


def test_bounded_private_publication(tmp_path, monkeypatch):
    import os

    from test_sta_assets import density, import_map

    from wedgetomo import sta_assets

    root = tmp_path / "p"
    storage.initialize(root, "books")
    image = tmp_path / "phantom.mrc"
    density(image)
    # Exercise the same streaming path on this small test volume.
    monkeypatch.setattr(sta_io, "MINIMUM", os.stat(image).st_size)
    monkeypatch.setenv("WEDGE_STA_READ_MIB_S", "60")
    rev = import_map(root, image, True)
    asset = sta_assets.load(root, rev)
    path = asset.file.locate(root, asset.name, verify=True)
    assert path != image and path.read_bytes() == image.read_bytes()
    assert storage.digest_reader.get() is None
    monkeypatch.setenv("WEDGE_STA_READ_MIB_S", "0")
    with pytest.raises(ValueError, match="at least"):
        sta_io.bandwidth()
    with pytest.raises(ValueError, match="at least"):
        asset.file.locate(root, asset.name, verify=True)


def test_stream_read_pacing_keeps_cancellation_responsive(tmp_path, monkeypatch):
    file = tmp_path / "example"
    file.write_bytes(b"1234")
    monkeypatch.setattr(sta_io, "MINIMUM", 1)
    monkeypatch.setattr(sta_io, "MIB", 1)
    monkeypatch.setenv("WEDGE_STA_READ_MIB_S", "8")
    now = [0.0]
    calls = []
    monkeypatch.setattr(sta_io.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(
        sta_io.time, "sleep", lambda dt: now.__setitem__(0, now[0] + dt)
    )
    with sta_io.plane_read(file, lambda: calls.append(True)):
        now[0] = 0.2
    assert calls == [True] and now[0] == 0.5
