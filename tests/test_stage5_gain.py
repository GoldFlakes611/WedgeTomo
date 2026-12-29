"""Physical detector gain checks, independent of the application transform code."""

import hashlib
import itertools

import numpy as np
import pytest
from sensor_fixtures import HITS, asset, digest, eer_spec, falcon, mrc, render, spec

from wedgetomo import detector


def setup_pair(root, transpose, fx, fy, operation, normalize):
    t, y, x = np.indices((3, 5, 7))
    recording = (13 * x + 3 * x * y + 102 * t + y + 1).astype("<i2")
    movie = mrc(root / "acquisition.mrc", recording, 1, order=">")
    h, w = (7, 5) if transpose else (5, 7)
    values = ((np.arange(w * h) + 3) / 16).astype("<f4").reshape(h, w)
    reference = mrc(root / "factor.mrc", values[None], 2)
    expected = np.zeros((5, 7), dtype="<f4")
    for j, i in itertools.product(range(h), range(w)):
        tx, ty = (j, i) if transpose else (i, j)
        expected[4 - ty if fy else ty, 6 - tx if fx else tx] = values[j, i]
    doc = spec(
        movie,
        encoding="mrc2014",
        role="movie",
        frames=3,
        gain_state="uncorrected",
        defect_state="absent",
        calibration=dict(
            file=asset(reference),
            encoding="mrc2014",
            operation=operation,
            normalization=normalize,
            transpose=transpose,
            flip_x=fx,
            flip_y=fy,
            oriented_sha256=digest(expected),
        ),
    )
    return doc, recording, expected


@pytest.mark.parametrize(
    "transpose,fx,fy,operation,normalize",
    tuple(
        itertools.product(
            (False, True),
            (False, True),
            (False, True),
            ("multiply", "divide"),
            ("none", "mean-one"),
        )
    ),
)
def test_all_orientations_and_normalizations(
    tmp_path, transpose, fx, fy, operation, normalize, monkeypatch
):
    doc, recording, weights = setup_pair(
        tmp_path, transpose, fx, fy, operation, normalize
    )
    mean = sum(map(float, weights.ravel())) / weights.size
    divisor = mean if normalize == "mean-one" else 1.0
    wanted = np.empty_like(recording, dtype="<f8")
    for t, y, x in np.ndindex(recording.shape):
        v = float(recording[t, y, x])
        g = float(weights[y, x]) / divisor
        wanted[t, y, x] = v * g if operation == "multiply" else v / g
    collected = np.zeros_like(wanted)

    def record(t, row, band):
        assert band.dtype.str == "<f8" and not band.flags.writeable
        collected[t, row : row + len(band)] = band

    monkeypatch.setattr(detector.mrc2014, "BAND", 44)
    request = detector.Request.model_validate(doc)
    result = detector.inspect(request, tmp_path, observe=record)
    assert result.gain.native_mean == mean
    assert result.gain.normalization_divisor == divisor
    assert [p.sha256 for p in result.gain.planes] == list(map(digest, wanted))
    assert [p.sha256 for p in result.planes] == list(map(digest, recording))
    np.testing.assert_allclose(collected, wanted, atol=1e-10, rtol=0)
    assert not np.allclose(collected, recording**2 / wanted.astype("f8"))
    assert not np.allclose(collected, wanted[:, ::-1, :])
    assert not np.allclose(collected, np.roll(wanted, 1, axis=2))
    # Each error preserves dimensions. Only independent calibration fixes the orientation.
    doc["calibration"]["flip_y"] = not fy
    with pytest.raises(ValueError, match="oriented gain"):
        detector.inspect(detector.Request.model_validate(doc), tmp_path)


def test_refuse_missing_incompatible_or_double_gain(tmp_path):
    doc, _, _ = setup_pair(tmp_path, True, False, True, "multiply", "none")
    r = detector.Request.model_validate
    for change in (
        dict(role="views"),
        dict(gain_state="applied"),
        dict(gain_state="unknown"),
        dict(defect_state="reported"),
    ):
        with pytest.raises(ValueError):
            r(doc | change)
    gain = doc["calibration"]
    with pytest.raises(ValueError, match="dimensions"):
        detector.preview(
            r(doc | dict(calibration=gain | dict(transpose=False))), tmp_path
        )
    with pytest.raises(FileNotFoundError):
        detector.inspect(
            r(
                doc
                | dict(
                    calibration=gain
                    | dict(file=gain["file"] | dict(path="missing.mrc"))
                )
            ),
            tmp_path,
        )
    for bad in (0.0, -0.1):
        data = np.ones((1, 7, 5), dtype="<f4")
        data[0, 3, 4] = bad
        p = mrc(tmp_path / "defect.mrc", data, 2)
        simple = spec(p, encoding="mrc2014", role="gain", frames=1)
        info = detector.inspect(r(simple), tmp_path)
        assert info.planes[0].nonpositive == 1 and "nonpositive" in info.limits[0]
        gain["file"] = asset(p)
        with pytest.raises(ValueError, match="nonpositive"):
            detector.inspect(r(doc), tmp_path)


def test_native_detector_reference_inherited_by_event_subpixels(tmp_path):
    pytest.importorskip("imagecodecs")
    tf = pytest.importorskip("tifffile")
    movie = falcon(tmp_path / "movie.eer")
    gain = tmp_path / "calibration.gain"

    # An asymmetric reference with integer offsets even at the last pixel.
    # Direct lookup maps the stored X flip without interpolating the map.
    def sample(x, y):
        return 1.0 + ((x % 31) + 2 * (y % 29)) / 128

    oriented = hashlib.sha256()

    def strips():
        for start in range(0, 4096, 64):
            block = sample(
                np.arange(4096)[None, :], np.arange(start, start + 64)[:, None]
            ).astype("<f4")
            oriented.update(block[:, ::-1].tobytes())
            yield block

    tf.imwrite(
        gain,
        strips(),
        shape=(4096, 4096),
        dtype="<f4",
        rowsperstrip=64,
        extratags=[(274, "H", 1, 2, False)],
        metadata=None,
        photometric="minisblack",
    )
    doc = eer_spec(movie, factor=2)
    doc.update(
        gain_state="uncorrected",
        defect_state="absent",
        calibration=dict(
            file=asset(gain),
            encoding="tiff",
            transpose=False,
            flip_x=True,
            flip_y=False,
            normalization="none",
            operation="divide",
            oriented_sha256=oriented.hexdigest(),
        ),
    )
    values = {}

    def capture(index, row, band):
        assert index == 0
        for y, x in zip(*np.nonzero(band), strict=True):
            values[int(x), row + int(y)] = float(band[y, x])

    report = detector.inspect(
        detector.Request.model_validate(doc), tmp_path, observe=capture
    )
    assert report.gain.header.orientation == 2 and not report.render.gain_applied
    assert report.render.selected_events == sum(map(len, HITS))
    expected = {}
    for frame in HITS:
        for x, y in render(frame, 2):
            expected[x, y] = expected.get((x, y), 0.0) + 1.0 / sample(
                4095 - x // 2, y // 2
            )
    assert values == pytest.approx(expected, abs=1e-10, rel=0)
    wrong_name = gain.rename(tmp_path / "other.gain")
    doc["calibration"]["file"] = asset(wrong_name)
    with pytest.raises(ValueError, match="basename"):
        detector.preview(detector.Request.model_validate(doc), tmp_path)
