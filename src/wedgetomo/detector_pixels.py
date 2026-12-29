"""Per-section evidence and optional reference calibration in the detector frame."""

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import BinaryIO

import numpy as np
from numpy.typing import NDArray

from . import mrc2014, tiff_raster
from .detector_records import Calibration
from .geometry import require
from .measured import XY, Positive, Record, Sha
from .pixelio import Samples
from .streaming import Monitor

Header = mrc2014.Header | tiff_raster.Header
Raster = mrc2014.Header | tiff_raster.Layout
Observer = Callable[[int, int, Samples], None]


class Plane(Record):
    index: int
    samples: int
    sha256: Sha
    minimum: float
    maximum: float
    mean: float
    nonpositive: int


class Summary:
    """Hash and measure samples before the next band replaces them."""

    def __init__(self, index: int) -> None:
        self.index = index
        self.sha = hashlib.sha256()
        self.low = math.inf
        self.high = -math.inf
        self.count = 0
        self.nonpositive = 0
        self.sums: list[float] = []

    def add(self, row: int, pixels: Samples) -> None:
        require(
            self.count == row * pixels.shape[1], "missing or repeated detector band"
        )
        self.sha.update(pixels)
        self.low = min(self.low, float(np.min(pixels)))
        self.high = max(self.high, float(np.max(pixels)))
        self.nonpositive += int(np.count_nonzero(pixels <= 0))
        self.count += pixels.size
        self.sums.append(float(np.sum(pixels, dtype=np.float64)))

    def finish(self, xy: XY) -> Plane:
        require(self.count == math.prod(xy), "incomplete plane")
        return Plane(
            index=self.index,
            samples=self.count,
            sha256=self.sha.hexdigest(),
            minimum=self.low,
            maximum=self.high,
            mean=math.fsum(self.sums) / self.count,
            nonpositive=self.nonpositive,
        )


def shape(header: Header) -> XY:
    if isinstance(header, mrc2014.Header):
        return header.dimensions_crs[0], header.dimensions_crs[1]
    return header.xy


def describe(source: Raster) -> Header:
    return source.header if isinstance(source, tiff_raster.Layout) else source


def check_shape(calibration: Calibration, header: Header, detector_xy: XY) -> None:
    xy = shape(header)
    require(
        math.prod(xy) <= 4096**2, "gain application exceeds the native detector limit"
    )
    require(
        (xy[::-1] if calibration.transpose else xy) == detector_xy,
        "oriented gain dimensions do not match native detector",
    )
    if isinstance(header, mrc2014.Header):
        require(
            header.axes_crs == (1, 2, 3) and header.first_xyz_A == (0.0, 0.0, 0.0),
            "ambiguous gain axes or origin",
        )


class GainResult(Record):
    header: Header
    oriented_sha256: Sha
    native_mean: Positive
    normalization_divisor: Positive
    planes: tuple[Plane, ...]


@dataclass(frozen=True)
class Correction:
    pixels: NDArray[np.float32]
    mean: float
    divisor: float
    spec: Calibration
    header: Header

    @classmethod
    def load(
        cls, stream: BinaryIO, layout: Raster, spec: Calibration, monitor: Monitor
    ) -> "Correction":
        header = describe(layout)
        w, h = shape(header)
        gain = np.empty((h, w), dtype="<f4")
        for row, pixels in layout.bands(stream, 0):
            monitor.poll()
            gain[row : row + len(pixels)] = pixels
        require(
            float(np.min(gain)) > 0, "nonpositive gain, defect treatment is unavailable"
        )
        mean = float(gain.mean(dtype=np.float64))
        oriented = gain.T if spec.transpose else gain
        if spec.flip_x:
            oriented = oriented[:, ::-1]
        if spec.flip_y:
            oriented = oriented[::-1, :]
        sha = hashlib.sha256()
        for start in range(0, len(oriented), 64):
            monitor.poll()
            sha.update(np.ascontiguousarray(oriented[start : start + 64]))
        require(
            sha.hexdigest() == spec.oriented_sha256,
            "oriented gain digest contradicts detector calibration",
        )
        return cls(
            oriented,
            mean,
            mean if spec.normalization == "mean-one" else 1.0,
            spec,
            header,
        )

    def apply(self, row: int, raw: Samples, factor: int) -> NDArray[np.float64]:
        # Each rendered subpixel inherits its native pixel's correction. The
        # count product remains unsigned and never contains calibrated values.
        first = row // factor
        height = len(raw) // factor
        weights = self.pixels[first : first + height].astype("<f8") / self.divisor
        corrected = raw.astype("<f8")
        blocks = corrected.reshape(height, factor, -1, factor)
        if self.spec.operation == "divide":
            blocks /= weights[:, None, :, None]
        else:
            blocks *= weights[:, None, :, None]
        require(np.isfinite(corrected).all(), "nonfinite calibrated sample")
        return corrected


class Calibrator:
    def __init__(
        self,
        correction: Correction,
        factor: int,
        monitor: Monitor,
        observe: Observer | None,
        xy: XY,
    ) -> None:
        self.correction = correction
        self.factor = factor
        self.monitor = monitor
        self.observe = observe
        self.xy = xy
        self.planes: list[Plane] = []
        self.current: Summary | None = None

    def __call__(self, index: int, row: int, raw: Samples) -> None:
        if self.current is None or self.current.index != index:
            if self.current is not None:
                self.planes.append(self.current.finish(self.xy))
            self.current = Summary(index)
        for n in range(0, len(raw), 32):
            self.monitor.poll()
            values = self.correction.apply(row + n, raw[n : n + 32], self.factor)
            self.current.add(row + n, values)
            if self.observe is not None:
                values.flags.writeable = False
                self.observe(index, row + n, values)

    def result(self) -> GainResult:
        assert self.current is not None
        planes = (*self.planes, self.current.finish(self.xy))
        c = self.correction
        return GainResult(
            header=c.header,
            oriented_sha256=c.spec.oriented_sha256,
            native_mean=c.mean,
            normalization_divisor=c.divisor,
            planes=planes,
        )


def measure(
    stream: BinaryIO,
    layout: Raster,
    count: int,
    monitor: Monitor,
    observe: Observer | None,
) -> tuple[Plane, ...]:
    result = []
    xy = shape(describe(layout))
    for index in range(count):
        monitor.poll()
        summary = Summary(index)
        for row, band in layout.bands(stream, index):
            monitor.poll()
            summary.add(row, band)
            if observe is not None:
                band.flags.writeable = False
                observe(index, row, band)
            del band
        result.append(summary.finish(xy))
    return tuple(result)
