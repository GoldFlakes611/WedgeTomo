"""User-supplied resource requests and their exact, argument-only Slurm translation."""

import os
import re
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from .bundle import Strict
from .geometry import require
from .placement import Array, Fixed, Pool, Preview, Request, preview
from .storage import Record

Word = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,47}$")]
Identity = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]


class Site(Strict):
    cluster: Literal["wtlab"] = "wtlab"
    account: Word = "lab"
    partition: Literal["lab"] = "lab"
    qos: Word | None = None
    constraint: Word | None = None


class Member(Strict):
    job: int = Field(gt=0, lt=2**63)
    series: Word


class Batch(Strict):
    site: Site = Field(default_factory=Site)
    request: Request
    members: list[Member] = Field(min_length=1, max_length=1000)

    @model_validator(mode="after")
    def compatible(self) -> Self:
        n = len(self.members)
        require(n == self.request.tasks, "task count differs from frozen member list")
        require(len({m.job for m in self.members}) == n, "duplicate job number")
        require(len({m.series for m in self.members}) == n, "duplicate series")
        q = self.request
        require(
            isinstance(q.placement, Array | Fixed),
            "expected array or fixed Slurm placement",
        )
        require(
            q.task.engine in ("probe", "imod", "relion"), "unsupported Slurm engine"
        )
        require(
            q.task.ranks == q.task.threads_per_rank == 1,
            "lab tasks require one rank and one thread",
        )
        require(
            q.max_concurrent <= (2 if q.task.engine == "probe" else 1),
            "lab ceiling is two probes or one native task",
        )
        require(q.wall_time_s <= 3600, "lab wall time exceeds one hour")
        preview(q)
        return self

    @property
    def array(self) -> bool:
        return isinstance(self.request.placement, Array) and len(self.members) > 1

    def layout(self, observed: Pool | None = None) -> Preview:
        q = self.request
        placement = q.placement
        if isinstance(placement, Array | Fixed) and observed is not None:
            if placement.eligible is not None:
                require(
                    placement.eligible == observed,
                    "eligible host profile differs from live lab",
                )
            placement = placement.model_copy(update={"eligible": observed})
            q = q.model_copy(update={"placement": placement})
        return preview(q)

    def settings(self, observed: Pool | None = None) -> Record:
        """Static planning remains available on a machine without Slurm."""
        plan = self.layout(observed)
        q = plan.request
        fixed = q.placement if isinstance(q.placement, Fixed) else None
        nodes = fixed.allocation.nodes if fixed else 1
        host = fixed.allocation.per_node if fixed else plan.per_task
        minutes = (q.wall_time_s + 59) // 60
        options = [
            "--parsable",
            "--no-requeue",
            "--export=NIL",
            f"--account={self.site.account}",
            f"--partition={self.site.partition}",
            f"--time={minutes}",
            f"--nodes={nodes}",
            "--cpus-per-task=1",
            f"--ntasks-per-node={host.cpus}",
            f"--mem={host.memory_mib}M",
        ]
        if host.gpus:
            options.append(f"--gres=gpu:{host.gpus}")
        if self.site.qos:
            options.append(f"--qos={self.site.qos}")
        if self.site.constraint:
            options.append(f"--constraint={self.site.constraint}")
        if self.array:
            options.append(f"--array=0-{q.tasks - 1}%{plan.concurrency_ceiling}")
        return {
            "site": self.site.model_dump(),
            "mode": "fixed" if fixed else "array" if self.array else "single",
            "preview": plan.model_dump(),
            "per_node": host.model_dump(),
            "nodes_per_allocation": nodes,
            "effective_wall_time_s": minutes * 60,
            "sbatch": options,
            "simulated_devices_only": True,
        }


def private_path(path: Path) -> None:
    # Slurm expands % tokens in filenames, even when argv is shell-quoted.
    require(
        path.is_absolute()
        and re.fullmatch(r"[/a-zA-Z0-9_. -]+", str(path))
        and path.resolve(strict=True) == path,
        "unsafe or inaccessible shared path",
    )
    info = path.stat()
    require(
        path.is_dir()
        and info.st_uid == os.geteuid()
        and not info.st_mode & 0o077
        and os.access(path, os.R_OK | os.W_OK | os.X_OK),
        "shared path must be a private writable directory",
    )
