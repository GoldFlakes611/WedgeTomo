"""Compact run receipts for local STA measurements, independent of the work tree."""

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, JsonValue, model_validator

from .geometry import require
from .measured import Name, Positive, Record, Sha
from .science import Build, Identity, Index0, Nonnegative
from .storage import encode

Status = Literal["succeeded", "failed", "blocked", "cancelled", "interrupted"]
Samples = tuple[float, ...]


class Device(Record):
    model: Name
    driver: Name
    uuid: Name
    memory_mib: Index0


class HalfMaps(Record):
    group: Name
    half1: Sha
    half2: Sha
    frequency_per_A: Samples
    fsc: Samples
    criterion: Name
    resolution_A: Positive | None
    mask: Sha | None = None

    @model_validator(mode="after")
    def matched(self) -> Self:
        x = self.frequency_per_A
        require(
            self.half1 != self.half2
            and len(x) == len(self.fsc) > 0
            and x[0] >= 0
            and all(a < b for a, b in zip(x, x[1:], strict=False))
            and all(abs(v) <= 1.000001 for v in self.fsc),
            "invalid half-map or FSC pairing",
        )
        return self


class Resources(Record):
    seconds: Nonnegative | None
    peak_ram_bytes: int | None = Field(ge=0)
    peak_vram_bytes: int | None = Field(ge=0)
    retained_bytes: int | None = Field(ge=0)
    peak_scratch_bytes: int | None = Field(ge=0)
    method: dict[Name, Name]
    missing: dict[Name, Name]

    @model_validator(mode="after")
    def measured(self) -> Self:
        for key in (
            "seconds",
            "peak_ram_bytes",
            "peak_vram_bytes",
            "retained_bytes",
            "peak_scratch_bytes",
        ):
            absent = getattr(self, key) is None
            require(
                (key in self.missing) == absent and (absent or key in self.method),
                f"record method or missing reason for {key}",
            )
        return self


class Run(Record):
    """One operation or failed attempt. The SHA-256 of the receipt is its ID."""

    format: Literal["wedge.benchmark/1"] = "wedge.benchmark/1"
    label: Name
    operation: Name
    qualification: Literal["synthetic", "EMPIAR-10164", "EMPIAR-10491"]
    phase: Literal["wedge", "control"]
    utc: Name
    baseline: Sha | None
    code: Name
    builds: tuple[Build, ...] = Field(min_length=1)
    host: Name
    devices: tuple[Device, ...]
    inputs: dict[Name, Sha]
    selection: Name | None
    particle_ids: tuple[Identity, ...]
    halves: dict[Identity, Literal[1, 2]]
    recipe: dict[str, JsonValue]
    effective: dict[str, JsonValue]
    result: dict[Name, Sha]
    resources: Resources
    status: Status
    failure: Name | None
    curves: tuple[HalfMaps, ...] = ()
    omissions: dict[Name, Name]
    evidence: tuple[Name, ...]

    @property
    def count(self) -> int:
        return len(self.particle_ids)

    @model_validator(mode="after")
    def traceable(self) -> Self:
        require(
            (self.status == "succeeded") == (self.failure is None),
            "retain failure reason",
        )
        require(
            len(set(self.particle_ids)) == self.count
            and self.halves.keys() <= set(self.particle_ids),
            "unidentified particle or duplicate ID",
        )
        for key, present in (
            ("inputs", bool(self.inputs)),
            ("selection", bool(self.selection)),
            ("halves", self.count > 0 and len(self.halves) == self.count),
            ("curves", bool(self.curves)),
            ("devices", bool(self.devices)),
            ("result", bool(self.result)),
        ):
            require(present or key in self.omissions, f"record missing {key} reason")
        return self

    def canonical(self) -> str:
        return encode(self.model_dump(mode="json")) + "\n"

    @property
    def id(self) -> str:
        from .snapshot import fingerprint

        return fingerprint(self.canonical())

    def save(self, directory: Path) -> Path:
        """Append by content identity. Never replace a baseline or an earlier failure."""
        path = directory / (self.id + ".json")
        if self.baseline:
            load(directory, self.baseline)
        with path.open("x", encoding="utf-8") as f:
            f.write(self.canonical())
        return path

    def differences(self, other: Self) -> tuple[str, ...]:
        keys = (
            "label",
            "operation",
            "qualification",
            "host",
            "builds",
            "devices",
            "inputs",
            "selection",
            "particle_ids",
            "halves",
            "effective",
        )
        return tuple(k for k in keys if getattr(self, k) != getattr(other, k))


def load(directory: Path, run_id: str) -> Run:
    import re

    require(bool(re.fullmatch("[a-f0-9]{64}", run_id)), "expected benchmark ID")
    run = Run.model_validate_json((directory / (run_id + ".json")).read_bytes())
    require(run.id == run_id, "benchmark receipt differs from its identifier")
    return run


def index(directory: Path) -> str:
    rows = [
        "# Stage 7 processing measurements",
        "",
        "A dash in the comparison column marks the first measurement. Differences identify changes to check before comparing runs. See the linked receipts for methods, missing metrics and qualifications.",
        "",
        "| Run | Workload | Operation | Status | Particles | Seconds | Difference from baseline |",
        "|---|---|---|---|---:|---:|---|",
    ]
    for run in sorted(
        (load(directory, path.stem) for path in directory.glob("*.json")),
        key=lambda item: item.utc,
    ):
        changed = "—"
        if run.baseline:
            changes = run.differences(load(directory, run.baseline))
            changed = ", ".join(changes) or "matched"
        seconds = run.resources.seconds
        rows.append(
            f"| [{run.id[:12]}]({run.id}.json) | {run.label} | {run.operation} | {run.status} | {run.count} | {seconds if seconds is not None else 'unmeasured'} | {changed} |"
        )
    return "\n".join(rows) + "\n"
