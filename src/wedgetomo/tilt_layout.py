"""Memory and launch geometry of the pinned IMOD 5.1.12 perpendicular profile."""

import math
import re
from collections.abc import Iterable, Sized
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
        self,
        memory: list[tuple[int, int, int]],
        kernels: Iterable[tuple[int, int, str]],
    ) -> None:
        """Reconstruct the per-load work, in time order, from the trace itself."""
        require(
            isinstance(kernels, Sized) and len(kernels) <= 1_000_000,
            "oversized serial IMOD trace",
        )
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
        self._allocations(memory, first, last, transform)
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

    def _buffers(self, stride: int) -> tuple[list[int], list[int]]:
        # The qualified RTX 2080 driver returns rows pitched to 512 bytes.
        # gpuDone (gpubp.cu:612–636) releases the pitched slice first,
        # then the two Fourier buffers, then the forward and inverse plans.
        row = 512 * ((self.width * 4 + 511) // 512)
        data = [row * self.depth, 4 * self.plane, 4 * self.plane]
        work: list[int] = []
        if stride > 3:
            # Each packed cuFFT plan needs a workspace. Factored stages
            # use the padded line, otherwise the packed complex line.
            floats = self.plane
            if stride == 7:
                floats -= 2 * len(self.angles)
            work = [4 * floats] * 2
        # The cuFFT module allocation is specific to the pinned runtime.
        module = [6_811_504]
        return data + module + work, data + work + module

    def check_counts(
        self, kernels: int, filters: int, backprojections: int, peak: int
    ) -> None:
        """Check the feasible job counters when the detailed trace is offline."""
        stride, remainder = divmod(kernels - backprojections, self.height)
        fft = fft_width(self.width) // 2
        require(
            filters == self.height
            and backprojections == self.height * len(self.regions())
            and not remainder
            and (
                stride == 3
                or 7 <= stride <= 5 + 2 * (fft.bit_length() - 1)
                and stride % 2 == 1
            )
            and peak == sum(self._buffers(stride)[0]),
            "GPU counters disagree with the IMOD projection geometry",
        )

    def _allocations(
        self,
        memory: list[tuple[int, int, int]],
        first: int,
        last: int,
        transform: list[str],
    ) -> None:
        setup, cleanup = self._buffers(len(transform))
        require(
            len(memory) == len(setup) + len(cleanup)
            and [(op, size) for _, op, size in memory]
            == [(1, n) for n in setup] + [(2, n) for n in cleanup]
            and all(a[0] < b[0] for a, b in zip(memory, memory[1:], strict=False))
            and memory[len(setup) - 1][0] <= first
            and memory[len(setup)][0] >= last,
            "CUDA allocations disagree with IMOD slice, filter or plan lifetime",
        )


FILTER = "_Z9filterFFTPfS_iif"
EDGE = "_Z10bpNoXtTestPfiyiiiiiififfff"
FAST = "_Z10bpNoXtFastPfiyiiiiififff"


# Complete, single-precision Itanium names emitted by the qualified cuFFT.
# Prefix checks cannot distinguish double precision or a truncated symbol.
_PACK = "_Z14kernel_wrapperIjXadL_Z19packR2C_kernel_implIjfEvR14RealComplex_stIT_ES2_EEEvS3_"
_UNPACK = "_Z14kernel_wrapperIjXadL_Z21repackC2C_kernel_implIjfEvR14RealComplex_stIT_ES2_EEEvS3_"
_POST = "_Z18postprocess_kernelIfjL20loadstore_modifier_t2EEv19real_complex_args_tIT0_E"
_PRE = "_Z17preprocess_kernelIfjL20loadstore_modifier_t2EEv19real_complex_args_tIT0_E"
_FFT = re.compile(
    r"_Z(15regular_fft_r2c|15regular_fft_c2r|11regular_fft|10vector_fft|18regular_fft_factor|16prime_fft_factor)"
    r"ILj([1-9][0-9]*)E3EPTIJ((?:Lj[1-9][0-9]*E)+)EELj([1-9][0-9]*)ELj(0|[1-9][0-9]*)E(Lj1E)?"
    r"L9padding_t(6|14)EL9twiddle_t0EL20loadstore_modifier_t2EL8layout_t([01])Ejf"
    r"(21HostConfigPlaceholder)?Ev18kernel_arguments_tIT([78])_E"
)


def _stage(symbol: str) -> tuple[str, int]:
    match = _FFT.fullmatch(symbol)
    if not match or len(symbol) > 200:
        raise ValueError("unexpected CUDA transform kernel or precision")
    kind, n, digits, threads, gap, extra, _, layout, placeholder, arg = match.groups()
    count = int(n)
    factors = [int(k) for k in re.findall(r"Lj([0-9]+)E", digits)]
    prime = kind == "16prime_fft_factor"
    vector = kind == "10vector_fft"
    staged = kind.endswith("_factor")
    require(
        (layout == "1") == staged
        and bool(extra) == prime
        and bool(placeholder) != prime
        and (arg == "8") == prime
        and int(threads) <= 1024
        and int(gap) <= 1024
        and all(v > 1 for v in factors)
        and (
            (count == 13 and factors == [2])
            if prime
            else (len(factors) == 1 and count % factors[0] == 0)
            if vector
            else math.prod(factors) == count
        ),
        "CUDA transform sizes or plan arguments disagree",
    )
    return kind, count


def _transforms(names: list[str], width: int) -> None:
    """Recognize both fused and factored cuFFT plans used by this build."""
    require(names.count(FILTER) == 1, "missing IMOD Fourier filter")
    pivot = names.index(FILTER)
    if len(names) == 3:
        require(
            pivot == 1
            and _stage(names[0]) == ("15regular_fft_r2c", width)
            and _stage(names[2]) == ("15regular_fft_c2r", width)
            and names[0].replace("_r2c", "_c2r") == names[2],
            "CUDA transform direction or width disagrees with padded projections",
        )
        return
    require(
        3 <= pivot <= len(names) - 4
        and names[0] == _PACK
        and names[pivot - 1] == _POST
        and names[pivot + 1] == _PRE
        and names[-1] == _UNPACK
        and names[1 : pivot - 1] == names[pivot + 2 : -1],
        "unexpected CUDA transform boundaries or mismatched plans",
    )
    stages = [_stage(name) for name in names[1 : pivot - 1]]
    require(
        math.prod(n for _, n in stages) == width // 2
        and (
            stages[0][0] in ("11regular_fft", "10vector_fft")
            if len(stages) == 1
            else all(kind.endswith("_factor") for kind, _ in stages)
        ),
        "CUDA transform sizes disagree with padded projections",
    )
