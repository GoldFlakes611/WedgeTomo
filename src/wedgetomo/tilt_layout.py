"""Memory and launch geometry of the pinned IMOD 5.1.12 perpendicular profile."""

import math
import re
from dataclasses import dataclass

import numpy as np

from .geometry import require


def fft_width(width: int) -> int:
    # tilt.cpp:5286 uses niceFrame with even steps and prime factors <= 13.
    n = width + min(50, 2 * max(8, width // 20))
    while True:
        q = n
        for factor in (2, 3, 5, 7, 11, 13):
            while q % factor == 0:
                q //= factor
        if q == 1:
            return n
        n += 2


@dataclass(frozen=True)
class Layout:
    width: int
    height: int
    depth: int
    angles: tuple[float, ...]

    @property
    def plane(self) -> int:
        """Float count for one padded set of projection lines, including FFT storage."""
        return (fft_width(self.width) + 2) * len(self.angles)

    @property
    def output(self) -> int:
        return self.width * self.depth

    @property
    def base(self) -> int:
        # tilt.cpp:2878,4786,4815,5784. No alpha rotation, stretch,
        # supersampling, raw stack, buffered output or SIRT work arrays.
        return self.plane + self.output + 32 + min(80, self.height) * self.width

    @property
    def floats(self) -> int:
        # allocateArray computes a minimum of 160M floats, capped at the
        # whole stack. The supported geometry fits the 80-plane load.
        return min(160_000_000, self.base + self.height * self.plane)

    @property
    def load(self) -> int:
        return (self.floats - self.base) // self.plane

    def messages(self, gpu: bool) -> tuple[str, ...]:
        report = [f"Allocated {(self.floats + 131072) // 262144} MB for main arrays"]
        if gpu:
            # gpubp.cu:299–325,466–479,604. The message describes logical
            # bytes. It excludes pitch padding, cuFFT work and driver overhead.
            mib = (self.output + 3 * self.plane + 131072) // 262144
            report.extend(
                (
                    f"Allocated {mib} MB for arrays (including 1 input planes) on the GPU",
                    "Using GPU for backprojection",
                )
            )
        return (
            *report,
            "---------------------------",
            f"Total floats in main arrays {self.floats}",
            f"Radial weighting function {self.plane}",
            f"Output slice {self.output}",
            f"{self.load} Transposed projections {self.load * self.plane}",
        )

    def regions(self) -> tuple[str, ...]:
        """Ordered 16-pixel X blocks requiring bounds checks at the slice edges."""
        # gpubp.cu:1170–1237 checks the extreme Z samples of every tilt.
        # Match the float stores, double constants and centered 1-based
        # coordinates of the zero-offset nonsupersampled profile.
        center = self.width / 2 + 0.5
        left, right = 1, self.width
        f32 = np.float32
        for angle in self.angles:
            rad = float(f32(f"{angle:.12f}") * f32(0.01745329252))
            inv = float(f32(1) / f32(math.cos(rad)))
            sine = float(f32(-math.sin(rad)))
            for z in (0, self.depth - 1):
                intercept = float(f32((z - self.depth // 2 + 0.5) * sine + center))
                start = float(f32((1.0 - intercept) * inv + center))
                stop = float(f32(f32(f32(self.width - intercept) * inv) + center))
                left = max(left, math.ceil(start))
                right = min(right, math.ceil(stop) - 1)
        left_blocks = (left - 1 + 15) // 16
        fast_blocks = right // 16 - left_blocks
        if fast_blocks <= 0:
            return ("edge",)
        right_blocks = (self.width + 15) // 16 - (left_blocks + fast_blocks)
        return (
            ("edge",) * int(left_blocks > 0)
            + ("fast",)
            + ("edge",) * int(right_blocks > 0)
        )

    def check_trace(
        self, memory: list[tuple[int, int, int]], kernels: list[tuple[int, int, str]]
    ) -> None:
        """Reconstruct the per-load work, in time order, from the trace itself."""
        ordered = sorted(kernels)
        require(
            len(ordered) >= 4 * self.height
            and all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:], strict=False)),
            "missing or concurrent CUDA work in serial IMOD stream",
        )
        first, last = ordered[0][0], ordered[-1][1]
        # gpubp.cu:299–325,466–479. The first pitched slice and both FFT
        # buffers are set up before filtering. A CUDA array for the texture
        # need not appear in the memory activity records on this driver.
        setup = [size for time, op, size in memory if time <= first and op == 1]
        require(
            len(setup) >= 3
            and setup[0] >= 4 * self.output
            and setup[0] % (4 * self.depth) == 0
            and setup[1:3] == [4 * self.plane] * 2
            and not any(
                time < last and op == 2 and size in setup[:3]
                for time, op, size in memory
            ),
            "CUDA allocations disagree with IMOD output slice or filter buffers",
        )
        # All filters in a load run before the corresponding backprojections.
        # cuFFT may split one transform into several kernels. The same plan
        # and filter must be used once for every slice.
        names = [name for _, _, name in ordered]
        filters = [i for i, name in enumerate(names) if name == FILTER]
        require(
            len(filters) == self.height and len(filters) >= 2 and self.load >= 2,
            "incomplete per-slice CUDA filtering",
        )
        stride = filters[1] - filters[0]
        require(3 <= stride <= 128, "unexpected CUDA transform sequence")
        transform = names[:stride]
        _transforms(transform, fft_width(self.width))
        backproject = [EDGE if item == "edge" else FAST for item in self.regions()]
        require(
            len(names) == (len(backproject) + stride) * self.height,
            "CUDA launch count differs from projection geometry",
        )
        index = 0
        for start in range(0, self.height, self.load):
            n = min(self.load, self.height - start)
            end = index + n * (stride + len(backproject))
            require(
                names[index:end] == transform * n + backproject * n,
                "CUDA launch order differs from the IMOD filter or boundary regions",
            )
            index = end


FILTER = "_Z9filterFFTPfS_iif"
EDGE = "_Z10bpNoXtTestPfiyiiiiiififfff"
FAST = "_Z10bpNoXtFastPfiyiiiiififff"


def _transforms(names: list[str], width: int) -> None:
    """Recognize both fused and factored cuFFT plans used by this build."""
    require(names.count(FILTER) == 1, "missing IMOD Fourier filter")
    pivot = names.index(FILTER)
    if len(names) == 3:
        require(
            pivot == 1
            and re.match(rf"_Z[0-9]+\w+_fft_r2cILj{width}E", names[0])
            and re.match(rf"_Z[0-9]+\w+_fft_c2rILj{width}E", names[2]),
            "CUDA transform direction or width disagrees with padded projections",
        )
        return
    require(
        3 <= pivot <= len(names) - 4
        and "packR2C_kernel" in names[0]
        and "postprocess_kernel" in names[pivot - 1]
        and "preprocess_kernel" in names[pivot + 1]
        and "repackC2C_kernel" in names[-1],
        "unexpected CUDA transform boundaries",
    )
    for part in (names[1 : pivot - 1], names[pivot + 2 : -1]):
        factors = []
        for item in part:
            match = re.match(r"_Z[0-9]+\w+_fft(?:_factor)?ILj([0-9]+)E", item)
            if not match:
                raise ValueError("unexpected CUDA transform kernel")
            factors.append(int(match[1]))
        require(
            math.prod(factors) == width // 2,
            "CUDA transform sizes disagree with padded projections",
        )
