"""One host-local reservation for the ordered set of assigned CUDA devices."""

from __future__ import annotations

import ctypes
import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from . import device, gpu_lease, process_guard, sta_devices, storage
from .geometry import require
from .storage import Record


class Observer(device.Monitor):
    """Observe the physical UUID selected by the worker's driver inventory."""

    def __init__(
        self, board: sta_devices.Board, index: int, binding: sta_devices.Binding
    ):
        self.board = board
        self.index = index
        self.binding = binding

    def __enter__(self) -> Self:
        self.nvml = ctypes.CDLL("libnvidia-ml.so.1")
        self._call("nvmlInit_v2")
        try:
            self.handle = ctypes.c_void_p()
            self._call(
                "nvmlDeviceGetHandleByUUID",
                self.board.uuid.encode("ascii"),
                ctypes.byref(self.handle),
            )
            require(self.handle.value, "no assigned device")
            self.device = self.identity()
        except BaseException:
            self._call("nvmlShutdown")
            raise
        return self

    def identity(self) -> device.Device:
        uuid = self._string("nvmlDeviceGetUUID", self.handle)
        name = self._string("nvmlDeviceGetName", self.handle)
        driver = self._string("nvmlSystemGetDriverVersion")
        total = self._memory()[0]
        require(
            (uuid, name, driver, total // device.MIB)
            == (
                self.board.uuid,
                self.board.name,
                self.board.driver,
                self.board.total_mib,
            ),
            "GPU model, memory, driver or UUID differs from allocation",
        )
        return device.Device(
            uuid,
            name,
            driver,
            total,
            self.binding.visible,
            os.environ.get("NVIDIA_VISIBLE_DEVICES"),
            self.board.index,
            self.index,
        )


@dataclass
class Reservation:
    work: Path
    binding: sta_devices.Binding
    steps: tuple[int, ...]
    leases: tuple[gpu_lease.Lease, ...]

    @property
    def descriptors(self) -> tuple[int, ...]:
        return tuple(lease.fd for lease in self.leases)

    def start(self) -> None:
        for lease in self.leases:
            lease.start()

    def before_launch(self) -> list[device.Usage]:
        return [lease.before_launch() for lease in self.leases]

    def complete(self) -> None:
        """Leave the entire claim in place until all workers have drained."""
        claims = []
        for lease in self.leases:
            pending = lease.confirm()
            expected = gpu_lease._owner(self.work, lease.board.uuid)
            if os.path.lexists(pending):
                require(
                    gpu_lease._matches(pending, expected),
                    "GPU claim belongs to another attempt",
                )
                claims.append((pending, expected))
        while True:
            events = process_guard.verify(self.work)
            for event in events:
                if event["event"] == "starting":
                    expected_device = (
                        self.binding.visible if event["step"] in self.steps else None
                    )
                    require(
                        event.get("device") == expected_device,
                        "supervised GPU differs from allocation",
                    )
            relevant = [
                ev for ev in events if ev["step"] in self.steps or ev["event"] == "stop"
            ]
            clear = {}
            for lease in self.leases:
                drained = lease._drain(relevant, assignment=self.binding.visible)
                clear[lease.board.uuid] = [sample.record() for sample in drained]
            with process_guard.control_lock(self.work) as folder:
                if events != process_guard.verify(self.work):
                    continue
                storage.atomic(
                    folder / "gpu-drain",
                    storage.encode(
                        dict(
                            binding=self.binding.model_dump(mode="json"),
                            clear=clear,
                            events=events,
                        )
                    ),
                )
                storage.atomic(
                    gpu_lease._proof(self.work),
                    gpu_lease._owner(self.work, self.binding.visible),
                )
                break
        for pending, expected in claims:
            require(
                gpu_lease._matches(pending, expected),
                "GPU claim changed during cleanup",
            )
            pending.unlink()
            storage.sync_dir(pending.parent)


def binding_from(spec: Record) -> sta_devices.Binding:
    return sta_devices.Binding.model_validate_json(storage.encode(spec["binding"]))


@contextmanager
def reserve(
    work: Path, spec: Record, memory_mib: int, *, recover: bool = False
) -> Iterator[Reservation]:
    binding = binding_from(spec)
    steps = tuple(map(int, spec["workers"]))
    require(
        steps
        and binding.boards
        and len(set(d.uuid for d in binding.boards)) == len(binding.boards),
        "invalid device group",
    )
    with ExitStack() as stack:
        leases = {}
        # Acquire in global order, return in process-visible order.
        for index, board in sorted(
            enumerate(binding.boards), key=lambda pair: pair[1].uuid
        ):
            monitor = stack.enter_context(Observer(board, index, binding))
            lock, pending = gpu_lease._paths(board.uuid, create=True)
            try:
                fd = stack.enter_context(
                    storage.locked(lock, create=True, blocking=False)
                )
            except BlockingIOError as exc:
                raise gpu_lease.Busy(f"{board.uuid} already in use") from exc
            gpu_lease._check_fd(lock, fd)
            if not recover:
                if os.path.lexists(pending):
                    raise gpu_lease.Busy(f"{board.uuid} awaiting owner reconciliation")
                gpu_lease._admit(monitor.sample(), memory_mib, binding.vram_mib)
                device.disk(work.parent, memory_mib)
            leases[index] = gpu_lease.Lease(
                monitor.device, fd, work, memory_mib, binding.vram_mib, monitor, recover
            )
        yield Reservation(
            work, binding, steps, tuple(leases[i] for i in range(len(leases)))
        )


def verify(work: Path, spec: Record) -> None:
    binding = binding_from(spec)
    require(
        gpu_lease._matches(
            gpu_lease._proof(work), gpu_lease._owner(work, binding.visible)
        )
        and all(
            not os.path.lexists(gpu_lease._paths(b.uuid)[1]) for b in binding.boards
        ),
        "CUDA worker cleanup unconfirmed, reconcile the attempt",
    )
