"""Resource control and complete-only publication on local, disposable detector data."""

import hashlib
import json
import struct
import subprocess
import sys
import time

import pytest
from sensor_fixtures import HITS, asset, eer_spec, falcon, render, spec

from wedgetomo import capacity, detector, events, pixelio

anonymous = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="anonymous count export is Linux only"
)


@pytest.fixture
def movie(tmp_path):
    pytest.importorskip("imagecodecs")
    return falcon(tmp_path / "movie.eer")


@pytest.fixture
def limits(monkeypatch):
    monkeypatch.setenv("WEDGE_RESERVE_MIB", "64")
    monkeypatch.setenv("WEDGE_MEMORY_RESERVE_MIB", "64")
    state = dict(free=10**9, ram=10**9, pressure=0.0)
    monkeypatch.setattr(capacity, "free", lambda directory: state["free"])
    monkeypatch.setattr(capacity, "memory", lambda: (state["ram"], state["pressure"]))
    return state


@anonymous
def test_export_only_complete_native_counts_and_subpixel_origin(
    movie, tmp_path, monkeypatch
):
    out = tmp_path / "product.mrc"
    raw = eer_spec(movie, factor=2, allocation="uniform-nominal", nominal_e_A2=2.0)
    request = detector.Request.model_validate(raw)
    with monkeypatch.context() as m:
        m.setattr(
            detector, "_verify", lambda *a: pytest.fail("hash during header preview")
        )
        m.setattr(
            events,
            "render",
            lambda *a, **k: pytest.fail("render during header preview"),
        )
        estimate = detector.preview(request, tmp_path, output=out)
    assert not out.exists() and estimate.space.retained_bytes == 1024 + 8192**2 * 2
    assert estimate.space.peak_growth_bytes == estimate.space.retained_bytes + 2**20
    assert estimate.header.timeline.header_e_A2 == pytest.approx(2.5 / 1.6**2)
    progress = []

    def update(item):
        assert not out.exists()
        progress.append((item.unit, item.completed, item.total))

    report = detector.inspect(request, tmp_path, output=out, progress=update)
    assert progress == [("frame", 5, 5), ("group", 1, 1)]
    assert out.stat().st_size == estimate.space.retained_bytes
    assert report.render.gain_applied is False
    expected = {}
    for frame in HITS:
        for pixel in render(frame, 2):
            expected[pixel] = expected.get(pixel, 0) + 1
    with out.open("rb") as file:
        header = file.read(1024)
        assert struct.unpack_from("<4i", header) == (8192, 8192, 1, 6)
        assert struct.unpack_from("<3f", header, 196) == pytest.approx(
            (-0.4, -0.4, 0.0)
        )
        assert struct.unpack_from("<3f", header, 40) == pytest.approx(
            (0.8 * 8192, 0.8 * 8192, 0.8)
        )
        lo, hi, mean = struct.unpack_from("<3f", header, 76)
        assert (lo, hi) == (0, max(expected.values()))
        assert mean == pytest.approx(sum(expected.values()) / 8192**2)
        assert hashlib.sha256(header).hexdigest() == report.render.mrc_header_sha256
        assert (
            hashlib.file_digest(file, "sha256").hexdigest()
            == report.render.payload_sha256
        )
        for (x, y), value in expected.items():
            file.seek(1024 + 2 * (y * 8192 + x))
            assert int.from_bytes(file.read(2), "little") == value
    readback = detector.Request.model_validate(
        spec(out, encoding="mrc2014", role="counts", frames=1)
    )
    check = detector.inspect(readback, tmp_path)
    assert check.planes[0].sha256 == report.render.payload_sha256
    with pytest.raises(ValueError, match="already exists"):
        detector.inspect(request, tmp_path, output=out)
    assert asset(out)["sha256"] == readback.file.sha256


@anonymous
def test_reservation_and_space_drop_leave_no_partials(movie, tmp_path, limits):
    path = tmp_path / "destination.mrc"
    request = detector.Request.model_validate(eer_spec(movie))
    preview = detector.preview(request, tmp_path, output=path)
    limits["free"] = preview.space.peak_growth_bytes + 64 * capacity.MIB - 37
    assert detector.preview(request, tmp_path, output=path).space.shortfall_bytes == 37
    with pytest.raises(ValueError, match="short by 37"):
        detector.inspect(request, tmp_path, output=path)
    limits["free"] += 37
    with capacity.writer(tmp_path), pytest.raises(ValueError, match="reserve"):
        detector.inspect(request, tmp_path, output=path)

    def drop(index, row, counts):
        assert not path.exists()
        limits["free"] = 64 * capacity.MIB

    with pytest.raises(ValueError, match="short by"):
        detector.inspect(request, tmp_path, output=path, observe=drop)
    assert list(tmp_path.iterdir()) == [movie]
    limits["free"] = 10**9
    detector.inspect(request, tmp_path, output=path)
    assert (
        path.stat().st_size == preview.space.retained_bytes
        and asset(movie) == request.file.model_dump()
    )


@pytest.mark.parametrize("key,value", [("ram", 319 * capacity.MIB), ("pressure", 1.0)])
def test_memory_admission_before_pixels(
    movie, tmp_path, limits, monkeypatch, key, value
):
    limits[key] = value
    monkeypatch.setattr(
        detector, "_verify", lambda *args: pytest.fail("bulk read despite pressure")
    )
    with pytest.raises(ValueError, match="memory"):
        detector.inspect(detector.Request.model_validate(eer_spec(movie)), tmp_path)


@anonymous
@pytest.mark.parametrize(
    "failure", ("interrupt", "cancel", "changed", "replaced", "other-output")
)
def test_interruption_and_input_invalidation(movie, tmp_path, monkeypatch, failure):
    monkeypatch.setattr(events, "ADDRESS_BUDGET", 1)
    out = tmp_path / "counts.mrc"
    request = detector.Request.model_validate(eer_spec(movie, factor=2))
    plan = detector.preview(request, tmp_path, output=out)
    assert plan.space.scratch_bytes > 0
    assert (
        plan.space.peak_growth_bytes
        == plan.space.scratch_bytes + plan.space.retained_bytes + capacity.MIB
    )
    when = None

    def interrupt(i, row, pixels):
        nonlocal when
        if when is not None:
            return
        when = time.monotonic()
        if failure == "changed":
            with movie.open("ab") as stream:
                stream.write(b"changed")
        if failure == "replaced":
            new = tmp_path / "new.eer"
            new.write_bytes(movie.read_bytes())
            new.replace(movie)
        if failure == "interrupt":
            raise KeyboardInterrupt
        if failure == "other-output":
            out.write_bytes(b"other completed output")

    error = {
        "interrupt": KeyboardInterrupt,
        "cancel": detector.Cancelled,
        "other-output": FileExistsError,
    }.get(failure, ValueError)
    with pytest.raises(error):
        detector.inspect(
            request,
            tmp_path,
            output=out,
            observe=interrupt,
            cancelled=lambda: failure == "cancel" and when is not None,
        )
    assert when is not None
    if failure == "cancel":
        elapsed = time.monotonic() - when
        assert elapsed <= 2
    if failure == "other-output":
        assert out.read_bytes() == b"other completed output"
    else:
        assert list(tmp_path.iterdir()) == [movie]
    with capacity.writer(tmp_path):
        pass


@anonymous
def test_crash_during_spill_and_output_then_clean_retry(movie, tmp_path):
    request = tmp_path / "source.json"
    request.write_text(json.dumps(eer_spec(movie, factor=2)))
    # Only this child exits itself after the first band. An unfinished
    # anonymous scratch file and unpublished destination die with the writer.
    code = """
import os
from pathlib import Path
from wedgetomo import detector, events
events.ADDRESS_BUDGET=1
detector.inspect(detector.load(Path('source.json')),Path('.'),output=Path('counts.mrc'),
                 observe=lambda i,r,b:os._exit(71))
"""
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, timeout=10
    )
    assert result.returncode == 71, result.stderr
    assert set(tmp_path.iterdir()) == {movie, request}
    request.write_text(json.dumps(eer_spec(movie)))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "wedgetomo.cli",
            "detector",
            "render",
            request.name,
            "--output",
            "counts.mrc",
            "--progress",
        ],
        cwd=tmp_path,
        capture_output=True,
        timeout=12,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["render"]["events"] == sum(map(len, HITS))
    assert (tmp_path / "counts.mrc").stat().st_size == 1024 + 4096**2 * 2
    assert set(tmp_path.iterdir()) == {movie, request, tmp_path / "counts.mrc"}


def test_invalid_or_missing_codec_never_publishes(movie, tmp_path, monkeypatch):
    spec = detector.Request.model_validate(eer_spec(movie))
    monkeypatch.setattr(pixelio, "CODECS", "different")
    with pytest.raises(ValueError, match="unsupported imagecodecs"):
        detector.inspect(spec, tmp_path)
    assert list(tmp_path.iterdir()) == [movie]
