"""Numerical oracles for the G0 S4-geometry profile."""

import hashlib
import math
import zlib
from dataclasses import replace

import numpy as np
import pytest

from wedgetomo.fields import (
    MAX_BLOCK,
    ArraySpec,
    Block,
    Detector,
    Displacement,
    Mapping,
    project_A,
    projection,
)
from wedgetomo.measured import Transform


def mapping(xy, local=None, scale=2.5):
    theta = math.radians(17)
    c, s = math.cos(theta), math.sin(theta)
    return Mapping(
        source=Detector(name="detector", xy=xy, angpix=2.5),
        target=Detector(name="aligned", xy=(160, 162), angpix=scale),
        rigid=Transform(matrix=(c, -s, s, c), shift_px=(0.375, -1.125)),
        local=local,
    )


@pytest.mark.parametrize("xy", [(159, 161), (160, 162)])
@pytest.mark.parametrize("scale", [2.5, 5.0])
def test_detector_forward_inverse_and_projection(xy, scale):
    transform = mapping(xy, scale=scale)
    for u, v in [(0, 0), (66.125, 37.75), (100, 112), (xy[0] - 1, xy[1] - 1)]:
        coords = complex(u - (xy[0] - 1) / 2, v - (xy[1] - 1) / 2) * 2.5
        rotated = coords * np.exp(1j * np.deg2rad(17))
        expected = (
            79.5 + 0.375 + rotated.real / scale,
            80.5 - 1.125 + rotated.imag / scale,
        )
        actual = transform.forward(u, v)
        assert np.allclose(actual, expected, rtol=0, atol=1e-10 / scale)
        assert np.allclose(transform.inverse(*actual), (u, v), rtol=0, atol=1e-10 / 2.5)
    assert project_A(projection(30), (5, 3, -9)) == pytest.approx(
        (5 * math.sqrt(3) / 2 - 4.5, 3)
    )
    assert project_A(projection(-30), (5, 3, -9))[0] > 8
    assert not np.allclose(transform.forward(*actual), actual)


def test_incompatible_frames_and_mirror():
    with pytest.raises(ValueError, match="rigid"):
        Transform(matrix=(1, 0, 0, -1), shift_px=(0, 0))
    with pytest.raises(ValueError):
        mapping((159, 161), scale=-2.5)
    with pytest.raises(ValueError):
        projection(math.nan)


def test_nonuniform_displacements_on_boundary_and_off_grid():
    grid = np.array(
        [[[1.0, -2.0], [0.1, 3.0], [-4.0, 2.0]], [[2.0, 1.0], [-3.0, 1.5], [0.0, -2.0]]]
    )
    block = Block.pack(grid, ("y", "x", "xy"), "Å")
    local = Displacement(
        block=block.spec.id, start_A=(-50, -20), step_A=(50, 40), shape_yx=(2, 3)
    )
    rigid = mapping((159, 161))
    model = mapping((159, 161), local)
    for i, j in [
        (0.0, 0.0),
        (2.0, 1.0),
        (1.0, 0.5),
        (1.25, 0.75),
        (0.1, 0.8),
        (0.4, 1.0),
        (0, 1),
    ]:
        p = (i * 50 - 50, j * 40 - 20)
        indexes = (79 + p[0] / 2.5, 80 + p[1] / 2.5)
        delta = np.array(
            [
                np.interp(i, range(3), row)
                for row in grid.transpose(0, 2, 1).reshape(-1, 3)
            ]
        ).reshape(2, 2)
        expected = (
            rigid.forward(*indexes)
            + np.average(delta, axis=0, weights=[1 - j, j]) / 2.5
        )
        assert np.allclose(
            model.forward(*indexes, block), expected, atol=1.0e-10 / 2.5, rtol=0
        )
    with pytest.raises(ValueError, match="outside"):
        local.at((50.000001, 0), block)
    with pytest.raises(ValueError, match="outside"):
        local.at((-50, -20.0001), block)
    with pytest.raises(ValueError, match="inverse"):
        model.inverse(79, 80)
    with pytest.raises(ValueError, match="missing"):
        model.forward(79, 80)
    with pytest.raises(ValueError, match="incompatible"):
        model.forward(
            79, 80, Block.pack(grid.transpose(1, 0, 2), ("y", "x", "xy"), "Å")
        )


@pytest.mark.parametrize("dtype", [">f8", "<f4", ">i4", "<u2", "u1", "<i8"])
def test_lossless_blocks_are_not_mutable_views(dtype):
    a = np.arange(20, dtype=dtype).reshape(4, 5).T
    b = Block.pack(a, ("view", "x"), "px")
    assert b.spec.dtype == a.dtype.newbyteorder("<").str
    decoded = b.decode()
    assert np.array_equal(decoded, a) and not decoded.flags.writeable
    a[:] = 0
    assert decoded.sum() == 190
    assert Block.pack(decoded, ("x", "view"), "px").spec.id != b.spec.id
    with pytest.raises(ValueError, match="corrupt|compressed|checksum"):
        replace(b, data=bytes([b.data[0] ^ 1]) + b.data[1:]).decode()


def test_block_resource_limits_and_trailing_streams():
    data = np.zeros((10, 10))
    b = Block.pack(data, ("x", "y"), "px")
    assert b.spec.encoding == "zlib"
    for broken in [
        b.data[:-1],
        b.data + zlib.compress(b"hidden"),
        zlib.compress(bytes(810)),
    ]:
        with pytest.raises(ValueError):
            replace(b, data=broken).decode()
    with pytest.raises(ValueError, match="size bound"):
        ArraySpec.model_validate(
            {**b.spec.model_dump(), "shape": (MAX_BLOCK, MAX_BLOCK)}
        )
    with pytest.raises(ValueError, match="label"):
        Block.pack(data, ("x", "x"), "px")
    with pytest.raises(ValueError, match="numeric"):
        Block.pack(np.array([{}], dtype=object), ("x",), "px")
    with pytest.raises(ValueError, match="nonfinite"):
        Block.pack(np.array([np.inf]), ("x",), "px")
    # Even a valid block digest cannot make a non-finite value admissible.
    raw = np.array([np.nan], dtype="<f8").tobytes()
    spec = ArraySpec(
        dtype="<f8",
        shape=(1,),
        axes=("frame",),
        unit="px",
        encoding="raw",
        sha256=hashlib.sha256(raw).hexdigest(),
    )
    with pytest.raises(ValueError, match="nonfinite"):
        Block(spec, raw).decode()


@pytest.mark.parametrize(
    "start,step",
    [
        (-181.4, 31.7),
        (-129.75, 5.3),
        (-85.3, 85.3),
        (0.7, 15.8),
        (-8.7, 26.3),
        (-1.17, 10.92),
        (-0.359, 10.248),
    ],
)
def test_closed_domain_in_queried_frame(start, step):
    import runpy
    from pathlib import Path

    grid = np.arange(12, dtype="<f8").reshape((2, 3, 2)) - 2.25
    block = Block.pack(grid, ("y", "x", "xy"), "Å")
    field = Displacement(
        block=block.spec.id,
        start_A=(start, -80.0),
        step_A=(step, 160.0),
        shape_yx=(2, 3),
    )
    model = mapping((160, 162), field)
    reader = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/stage4/read_wtmd.py")
    )["map_point"]
    reader.__globals__["array"] = lambda db, key: (
        block.spec.model_dump(mode="json"),
        grid,
    )
    view = {"transform_state": "known", "transform": model.model_dump(mode="json")}
    for col in (0, 2):
        for row in (0, 1):
            x = start + col * step
            y = row * 160.0 - 80.0
            u, v = model.source.index(x, y)
            if start == -129.75 and col == 2:
                # The exact binary endpoint is representable in index coordinates.
                # An intermediate rounding to Å would move it one ULP inward.
                u = 31.84
            delta = grid[row, col]
            assert field.at((x, y), block) == tuple(delta)
            predicted = (
                complex(x, y) * np.exp(1j * np.deg2rad(17)) + complex(*delta)
            ) / 2.5
            expected = (79.875 + predicted.real, 79.375 + predicted.imag)
            assert model.forward(u, v, block) == pytest.approx(
                expected, abs=4.0e-11, rel=0
            )
            assert reader(None, view, (u, v), False) == pytest.approx(
                expected, abs=4.0e-11, rel=0
            )
            outside = math.nextafter(u, math.inf if col else -math.inf)
            with pytest.raises(ValueError, match="outside"):
                model.forward(outside, v, block)
            with pytest.raises(ValueError):
                reader(None, view, (outside, v), False)
            with pytest.raises(ValueError, match="outside"):
                field.at((math.nextafter(x, math.inf if col else -math.inf), y), block)


@pytest.mark.parametrize("start,step", [(1e20, 0.5), (0.0, 1e308)])
def test_invalid_domain_range_rejected(start, step):
    with pytest.raises(ValueError, match="representable"):
        Displacement(
            block="0" * 64,
            start_A=(start, -80.0),
            step_A=(step, 160.0),
            shape_yx=(2, 3),
        )
