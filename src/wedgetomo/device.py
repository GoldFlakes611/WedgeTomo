"""Local, observational NVML access. A CPU request never opens the driver."""

import ctypes
import os
import re
import shutil
import stat
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Self

from .geometry import require
from .storage import Record

MIB = 1024 * 1024
QUALIFIED = ("NVIDIA GeForce RTX 2080", "610.88", 8192 * MIB)
UUID = re.compile(r"GPU-[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}")
ERRORS = (OSError, ValueError, AttributeError, ctypes.ArgumentError)


@dataclass(frozen=True)
class Device:
    uuid: str
    name: str
    driver: str
    total_bytes: int
    cuda_visible: str | None
    nvidia_visible: str | None
    physical_index: int = 0
    logical_index: int = 0

    def record(self) -> Record:
        return asdict(self)

    def validate(self, *, local: bool = True) -> None:
        require(
            UUID.fullmatch(self.uuid)
            and type(self.total_bytes) is int
            and (self.name, self.driver, self.total_bytes) == QUALIFIED
            and type(self.physical_index) is type(self.logical_index) is int
            and self.physical_index == self.logical_index == 0,
            "unqualified GPU model, driver, capacity or index",
        )
        # On a host with one physical board ordinal 0 and full UUID are
        # unambiguous. Do not turn a prefix, an empty mask or -1 into visibility.
        require(
            self.cuda_visible in (None, "0", self.uuid)
            and self.nvidia_visible in (None, "all", "0", self.uuid),
            "inherited device visibility excludes or ambiguously identifies the GPU",
        )
        if not local:
            return
        require(
            not any(
                k in os.environ
                for k in ("SLURM_JOB_ID", "SLURM_JOB_GPUS", "SLURM_STEP_GPUS")
            ),
            "physical GPU dispatch is qualified only outside Slurm",
        )


@dataclass(frozen=True)
class Usage:
    time_ns: int
    free_bytes: int
    board_bytes: int
    # Driver accounting may not provide per-process memory on WDDM.
    processes: dict[int, int | None]
    available_host_bytes: int
    memory_full_avg10: float

    def record(self) -> Record:
        return {
            **asdict(self),
            "processes": {str(k): v for k, v in self.processes.items()},
        }

    def admit(self, memory_mib: int, vram_mib: int) -> None:
        require(not self.processes, "GPU has another compute process")
        require(
            self.free_bytes >= (vram_mib + 1024) * MIB,
            "insufficient free VRAM including 1 GiB of headroom",
        )
        require(
            self.available_host_bytes >= (memory_mib + 1024) * MIB
            and self.memory_full_avg10 < 1.0,
            "insufficient host memory headroom or excessive memory pressure",
        )


def driver_device() -> os.stat_result:
    endpoint = Path("/dev/dxg").lstat()
    require(
        stat.S_ISCHR(endpoint.st_mode) and "WSL2" in os.uname().release,
        "the qualified WSL GPU character device is unavailable",
    )
    return endpoint


def host() -> tuple[int, float]:
    mem = Path("/proc/meminfo").read_text()
    available = re.search(r"^MemAvailable:\s+([0-9]+) kB$", mem, re.M)
    pressure = Path("/proc/pressure/memory").read_text()
    full = re.search(r"^full avg10=([0-9.]+) ", pressure, re.M)
    if not (full and available):
        raise ValueError("host memory telemetry unavailable")
    amount, avg = int(available[1]) * 1024, float(full[1])
    require(amount >= 0 and 0 <= avg <= 100, "invalid host memory telemetry")
    return amount, avg


def disk(path: Path, memory_mib: int) -> int:
    free = shutil.disk_usage(path).free
    require(
        free >= (2 * memory_mib + 1024) * MIB,
        "insufficient free disk space for GPU task",
    )
    return free


class _Process(ctypes.Structure):
    # nvmlProcessInfo_t used by nvmlDeviceGetComputeRunningProcesses_v3
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("used", ctypes.c_ulonglong),
        ("gpu_instance", ctypes.c_uint),
        ("compute_instance", ctypes.c_uint),
    ]


class Monitor:
    """One balanced NVML reference per observer. No CUDA contexts are created."""

    def __enter__(self) -> Self:
        require(sys.platform == "linux", "GPU observation requires Linux")
        driver_device()
        self.nvml = ctypes.CDLL("libnvidia-ml.so.1")
        self._call("nvmlInit_v2")
        try:
            count = ctypes.c_uint()
            self._call("nvmlDeviceGetCount_v2", ctypes.byref(count))
            require(count.value == 1, "expected exactly one physical GPU")
            self.handle = ctypes.c_void_p()
            self._call("nvmlDeviceGetHandleByIndex_v2", 0, ctypes.byref(self.handle))
            require(self.handle.value, "NVML returned no physical GPU")
            self.device = self.identity()
        except BaseException:
            self._call("nvmlShutdown")
            raise
        return self

    def __exit__(self, *args: object) -> None:
        self._call("nvmlShutdown")

    def _call(self, name: str, *args: object) -> None:
        status = getattr(self.nvml, name)(*args)
        if status:
            raise ValueError(f"{name} failed with NVML status {status}")

    def _string(self, name: str, *args: object) -> str:
        buf = ctypes.create_string_buffer(128)
        self._call(name, *args, buf, len(buf))
        return buf.value.decode("ascii")

    def _memory(self) -> tuple[int, int, int]:
        memory = (ctypes.c_ulonglong * 3)()
        self._call("nvmlDeviceGetMemoryInfo", self.handle, ctypes.byref(memory))
        total, free, used = memory
        require(
            total > 0 and free + used == total, "inconsistent GPU memory accounting"
        )
        return total, free, used

    def identity(self) -> Device:
        board = Device(
            self._string("nvmlDeviceGetUUID", self.handle),
            self._string("nvmlDeviceGetName", self.handle),
            self._string("nvmlSystemGetDriverVersion"),
            self._memory()[0],
            os.environ.get("CUDA_VISIBLE_DEVICES"),
            os.environ.get("NVIDIA_VISIBLE_DEVICES"),
        )
        board.validate()
        return board

    def sample(self) -> Usage:
        total, free, used = self._memory()
        require(
            total == self.device.total_bytes
            and self._string("nvmlDeviceGetUUID", self.handle) == self.device.uuid,
            "GPU changed during observation",
        )
        entries = (_Process * 128)()
        count = ctypes.c_uint(len(entries))
        self._call(
            "nvmlDeviceGetComputeRunningProcesses_v3",
            self.handle,
            ctypes.byref(count),
            entries,
        )
        require(count.value <= len(entries), "too many GPU processes")
        processes: dict[int, int | None] = {}
        for item in entries[: count.value]:
            require(
                item.pid > 0 and item.pid not in processes,
                "ambiguous GPU process accounting",
            )
            value = None if item.used == 2**64 - 1 else int(item.used)
            require(value is None or 0 <= value <= used, "invalid per-process memory")
            processes[item.pid] = value
        return Usage(time.time_ns(), free, used, processes, *host())
