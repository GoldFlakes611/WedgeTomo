"""Static resource planning. No scheduler queries, reservations or device discovery."""

from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from .bundle import Strict, parse_json
from .geometry import require

Positive = Annotated[int, Field(gt=0)]
Devices = Annotated[int, Field(ge=0)]


class Capacity(Strict):
    """One homogeneous host, or the share of a host requested for an allocation."""

    cpus: Positive
    memory_mib: Positive
    gpus: Devices = 0

    def times(self, count: int) -> "Capacity":
        return Capacity(
            cpus=self.cpus * count,
            memory_mib=self.memory_mib * count,
            gpus=self.gpus * count,
        )

    def slots(self, unit: "Capacity") -> int:
        slots = min(self.cpus // unit.cpus, self.memory_mib // unit.memory_mib)
        return min(slots, self.gpus // unit.gpus) if unit.gpus else slots

    def check_fit(self, unit: "Capacity") -> None:
        for name, needed in unit.model_dump().items():
            available = getattr(self, name)
            require(
                needed <= available,
                f"cannot fit on one host: {name} requires {needed}, available {available}",
            )


class Task(Strict):
    engine: Literal[
        "probe",
        "align",
        "imod",
        "relion",
        "measured-align",
        "measured-imod",
        "measured-relion",
        "imod.tilt-gpu",
        "warp.motion",
        "warp.ctf",
        "warp.reconstruct",
        "aretomo3.global",
        "aretomo3.fit",
        "aretomo3.reconstruct",
        "aretomo3.movies",
        "relion.aretomo2",
        "relion.aretomo2-wbp",
    ]
    memory_mib: Positive
    ranks: Positive = 1
    threads_per_rank: Positive = 1
    gpus: Devices = 0

    @model_validator(mode="after")
    def supported(self) -> Self:
        if self.engine != "probe":
            from .profiles import LOCAL_GPU, get

            if self.engine in LOCAL_GPU:
                require(self.gpus == 1, "local device operation requires one GPU")
                require(
                    self.memory_mib >= get(self.engine).memory_mib,
                    "below the native memory requirement",
                )
            else:
                require(self.gpus == 0, "other native engines are CPU-only")
            require(
                self.ranks == self.threads_per_rank == 1,
                "native engines require one rank and one thread",
            )
        return self

    def demand(self) -> Capacity:
        # Devices belong to the whole task, not to each of its ranks.
        return Capacity(
            cpus=self.ranks * self.threads_per_rank,
            memory_mib=self.memory_mib,
            gpus=self.gpus,
        )


class Pool(Strict):
    """Eligible physical limits, independent of current occupancy."""

    nodes: Positive
    per_node: Capacity


class Local(Strict):
    mode: Literal["local"]
    budget: Capacity


class Fixed(Strict):
    mode: Literal["fixed"]
    allocation: Pool
    eligible: Pool | None = None


class Array(Strict):
    mode: Literal["array"]
    eligible: Pool | None = None


class Request(Strict):
    task: Task
    tasks: Positive
    max_concurrent: Positive
    wall_time_s: Positive
    placement: Local | Fixed | Array = Field(discriminator="mode")


class Preview(Strict):
    request: Request
    per_task: Capacity
    wall_time_scope: Literal["task", "allocation", "array_element"]
    allocation_total: Capacity | None
    slots_per_node: int | None
    concurrency_ceiling: Positive
    peak_task_demand: Capacity
    peak_ranks: Positive
    simulated_gpus: bool


def preview(request: Request) -> Preview:
    """Compute an upper bound. Flexible elements have no common allocation."""
    lane = request.placement
    unit = request.task.demand()
    limit = min(request.tasks, request.max_concurrent)
    total = None
    slots = None
    scope: Literal["task", "allocation", "array_element"]
    from .profiles import LOCAL_GPU

    physical = request.task.engine in LOCAL_GPU
    require(
        not physical or isinstance(lane, Local), "physical GPU execution is local only"
    )
    if isinstance(lane, Local):
        if physical:
            require(
                lane.budget.gpus == 1, "expected one physical GPU in the local budget"
            )
        else:
            require(
                not lane.budget.gpus and not unit.gpus, "this local task is CPU-only"
            )
        lane.budget.check_fit(unit)
        slots = lane.budget.slots(unit)
        limit = min(limit, slots)
        total = lane.budget
        scope = "task"
    elif isinstance(lane, Fixed):
        allocation = lane.allocation
        require(
            request.task.engine == "probe" or not allocation.per_node.gpus,
            "native engines cannot reserve GPUs",
        )
        if lane.eligible:
            require(
                allocation.nodes <= lane.eligible.nodes,
                "too few eligible nodes for fixed allocation",
            )
            lane.eligible.per_node.check_fit(allocation.per_node)
        allocation.per_node.check_fit(unit)
        slots = allocation.per_node.slots(unit)
        limit = min(limit, slots * allocation.nodes)
        total = allocation.per_node.times(allocation.nodes)
        scope = "allocation"
    else:
        if lane.eligible:
            lane.eligible.per_node.check_fit(unit)
            slots = lane.eligible.per_node.slots(unit)
            limit = min(limit, slots * lane.eligible.nodes)
        scope = "array_element"
    return Preview(
        request=request,
        per_task=unit,
        wall_time_scope=scope,
        allocation_total=total,
        slots_per_node=slots,
        concurrency_ceiling=limit,
        peak_task_demand=unit.times(limit),
        peak_ranks=request.task.ranks * limit,
        simulated_gpus=not physical and bool(unit.gpus or (total and total.gpus)),
    )


def read(path: Path) -> Request:
    return Request.model_validate(parse_json(path.read_text(encoding="utf8")))
