"""Resolve physical board requests to the ordered CUDA allocation on a worker.

Keep the driver query in a short child. A long-lived client may submit several
jobs with different allocations and must never initialize a CUDA context.
"""

from __future__ import annotations

import csv
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import replace
from typing import Annotated, Self

from pydantic import Field, model_validator

from . import device, sta_native, sta_options
from . import science as s
from .geometry import require
from .measured import Name, Record, Size

Identifier = Annotated[int, Field(ge=0)] | Name
Index = Annotated[int, Field(ge=0)]


class Request(Record):
    """An empty layout assigns visible devices automatically. Null means CPU."""

    layout: tuple[tuple[Identifier, ...], ...] = ()
    vram_mib: Size = 4096


class Board(Record):
    index: Index
    uuid: Name
    name: Name
    driver: Name
    total_mib: Size

    @model_validator(mode="after")
    def check(self) -> Self:
        require(device.UUID.fullmatch(self.uuid), "expected a full NVIDIA GPU UUID")
        return self


def lookup(boards: Sequence[Board], key: Identifier) -> Board:
    found = [d for d in boards if key in (d.index, str(d.index), d.uuid)]
    if len(found) != 1:
        raise ValueError(f"GPU {key!r} unavailable or ambiguous in worker allocation")
    return found[0]


def allocation(
    boards: Sequence[Board], *, visible: str | None, container: str | None
) -> tuple[Board, ...]:
    """Apply full UUIDs or physical indices without treating 0 as 'first visible'."""

    def restrict(pool: Sequence[Board], names: str) -> tuple[Board, ...]:
        selected = tuple(lookup(pool, i.strip()) for i in names.split(","))
        require(
            len({d.uuid for d in selected}) == len(selected),
            "duplicate device in worker allocation",
        )
        return selected

    allowed = (
        tuple(boards) if container in (None, "all") else restrict(boards, container)
    )
    result = allowed if visible is None else restrict(allowed, visible)
    require(result, "no visible GPUs")
    return result


_DRIVER_QUERY = """
import ctypes as c, uuid
lib=c.CDLL('libcuda.so.1')
count=c.c_int()
def check(status):
    if status: raise RuntimeError('CUDA driver error %d' % status)
check(lib.cuInit(0))
check(lib.cuDeviceGetCount(c.byref(count)))
for i in range(count.value):
    dev=c.c_int()
    check(lib.cuDeviceGet(c.byref(dev),i))
    data=c.create_string_buffer(16)
    check(lib.cuDeviceGetUuid(c.byref(data),dev))
    print('GPU-'+str(uuid.UUID(bytes=data.raw)))
"""


def inventory() -> tuple[Board, ...]:
    """CUDA ordinals can differ from nvidia-smi indices. Join on UUID."""

    def query(argv: list[str]) -> str:
        try:
            return subprocess.run(
                argv, check=True, text=True, capture_output=True, timeout=15
            ).stdout
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError(
                f"GPU allocation probe failed for {argv[0]}: {exc}"
            ) from exc

    rows = query(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    boards = [
        Board(index=int(i), uuid=uuid, name=name, driver=driver, total_mib=int(mib))
        for i, uuid, name, driver, mib in csv.reader(
            rows.splitlines(), skipinitialspace=True
        )
    ]
    logical = query([sys.executable, "-I", "-c", _DRIVER_QUERY]).splitlines()
    require(logical, "no visible CUDA devices on this worker")
    return allocation(
        boards,
        visible=",".join(logical),
        container=os.environ.get("NVIDIA_VISIBLE_DEVICES"),
    )


class Binding(Record):
    """The worker receives only assigned UUIDs, ordered as in its allocation."""

    boards: tuple[Board, ...]
    indices: tuple[tuple[Index, ...], ...]
    ranks: Size
    threads: Size
    vram_mib: Size

    @property
    def visible(self) -> str:
        return ",".join(d.uuid for d in self.boards)

    @property
    def relion(self) -> str:
        return ":".join(",".join(map(str, group)) for group in self.indices)

    @property
    def devices(self) -> list[int]:
        require(
            self.ranks == self.threads == 1
            and all(len(row) == 1 for row in self.indices),
            "expected one worker per GPU",
        )
        return [r[0] for r in self.indices]


def resolve(
    req: Request,
    boards: Sequence[Board],
    *,
    refinement: sta_options.RefinementMode | None = None,
) -> Binding:
    require(boards, "no allocated GPUs")
    if refinement:
        require(refinement.gpu, "GPU layout on a CPU job")
        ranks, threads = refinement.ranks, refinement.threads
        groups = max(1, ranks - 1)
    else:
        ranks = threads = 1
        groups = len(req.layout) or len(boards)
    if req.layout:
        require(
            len(req.layout) == groups,
            "GPU group count must match worker ranks, exclude the MPI leader",
        )
        require(
            all(len(g) == threads for g in req.layout),
            "specify a GPU for each worker thread",
        )
        resolved = tuple(tuple(lookup(boards, d) for d in g) for g in req.layout)
    else:
        resolved = tuple(
            tuple(boards[(r * threads + t) % len(boards)] for t in range(threads))
            for r in range(groups)
        )
    selection = [b.uuid for group in resolved for b in group]
    if not refinement:
        require(
            len(selection) == len(set(selection)),
            "duplicate GPU, expected distinct worker devices",
        )
    assigned = tuple(b for b in boards if b.uuid in selection)
    require(
        all(b.total_mib >= req.vram_mib + 1024 for b in assigned),
        "requested VRAM leaves insufficient desktop reserve",
    )
    return Binding(
        boards=assigned,
        indices=tuple(tuple(assigned.index(d) for d in g) for g in resolved),
        ranks=ranks,
        threads=threads,
        vram_mib=req.vram_mib,
    )


def launcher(
    command: s.Command,
    ranks: int,
    threads: int,
    binding: Binding | None = None,
    *,
    delegates: tuple[str, ...] = (),
) -> sta_native.Call:
    """Compile a local, single-node RELION launch with its native libraries."""
    require(
        ranks > 0 and threads > 0 and (ranks > 1) == command.program.endswith("_mpi"),
        "RELION ranks do not match the worker binary",
    )
    if binding:
        require(
            command.program in ("relion_refine", "relion_refine_mpi"),
            "GPU refinement layout on an unsupported job",
        )
        require(
            (binding.ranks, binding.threads) == (ranks, threads),
            "GPU rank or thread mismatch",
        )
        args = command.arguments
        require(
            "--gpu" in args
            and args[args.index("--gpu") + 1 :][:1] == (binding.relion,),
            "GPU arguments disagree with the allocation",
        )
    else:
        require(
            "--gpu" not in command.arguments,
            "GPU execution requires a device assignment",
        )
    call = sta_native.relion(command, delegates=delegates)
    if binding:
        from . import sta_activity

        worker = sta_activity.target(
            command.program, sta_native.executable(command.program)[0]
        )
        call = replace(call, acceleration=sta_activity.Route(binding, (worker,)))
    env = {
        **call.env,
        "OMP_THREAD_LIMIT": str(threads),
        "OMP_NUM_THREADS": str(threads),
        "CUDA_VISIBLE_DEVICES": binding.visible if binding else "",
    }
    if ranks == 1:
        return replace(call, env=env)
    path, build = sta_native.executable("mpiexec")
    _, proxy = sta_native.executable("hydra_pmi_proxy")
    env.update(HYDRA_LAUNCHER="fork", UCX_TLS="self,sm")
    return replace(
        call,
        argv=[str(path), "-n", str(ranks), *call.argv],
        env=env,
        builds=(*call.builds, build, proxy),
    )
