"""Portable model catalog. Unknown revisions retain their original fields and arrays."""

import json
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import Field, JsonValue, model_validator

from .geometry import require
from .measured import Name, Record, Sha, Size
from .models import (
    Alignment,
    Blocks,
    Defocus,
    Grid,
    Motion,
    Patch,
    RejectionMask,
    Tilt,
    Weight,
)

if TYPE_CHECKING:
    from .science import Member

Known = Alignment | Defocus | Motion | RejectionMask | Tilt | Weight
TYPES: dict[str, type[Known]] = {
    "alignment": Alignment,
    "defocus": Defocus,
    "motion": Motion,
    "track-mask": RejectionMask,
    "tilt-refinement": Tilt,
    "weight": Weight,
}
Index = Annotated[int, Field(ge=0)]


def _arrays(p: Known) -> tuple[str, ...]:
    if isinstance(p, RejectionMask):
        return p.observations, p.flags
    if isinstance(p, Weight):
        return (p.values,)
    if isinstance(p, Alignment) and isinstance(p.residual, Patch):
        return (p.residual.coefficients,)
    if isinstance(p, Alignment) and isinstance(p.residual, Grid):
        return (p.residual.block,)
    if isinstance(p, Defocus):
        return (p.surface.block,)
    if isinstance(p, Motion):
        return (p.global_grid.block,) + ((p.local_grid.block,) if p.local_grid else ())
    return ()


class Uncertainty(Record):
    value: Annotated[float, Field(ge=0)]
    unit: Name
    meaning: Name


class Model(Record):
    """The envelope is stable even when the numerical basis is unknown."""

    id: Name
    family: Name
    revision: Size
    producer: Name
    build: Name
    view: Name | None
    frame: Name
    evidence: tuple[Name, ...] = Field(min_length=1)
    uncertainty: Uncertainty | None = None
    arrays: tuple[Sha, ...]
    parameters: dict[str, JsonValue]

    @classmethod
    def make(
        cls,
        id: str,
        p: Known,
        *,
        producer: str,
        build: str,
        view: str | None,
        frame: str,
        evidence: tuple[str, ...],
        uncertainty: Uncertainty | None = None,
    ) -> Self:
        family = next(k for k, schema in TYPES.items() if type(p) is schema)
        return cls(
            id=id,
            family=family,
            revision=1,
            producer=producer,
            build=build,
            view=view,
            frame=frame,
            evidence=evidence,
            uncertainty=uncertainty,
            arrays=_arrays(p),
            parameters=p.model_dump(mode="json"),
        )

    @property
    def known(self) -> bool:
        return self.family in TYPES and self.revision == 1

    def definition(self) -> Known:
        require(
            self.known, f"unsupported model {self.family}/{self.revision} for {self.id}"
        )
        typed = TYPES[self.family].model_validate_json(
            json.dumps(self.parameters, allow_nan=False)
        )
        require(
            self.arrays == _arrays(typed)
            and self.parameters == typed.model_dump(mode="json"),
            "model arrays or definition incomplete",
        )
        return typed

    @model_validator(mode="after")
    def complete(self) -> Self:
        require(
            len(self.evidence) == len(set(self.evidence)), "duplicate model evidence"
        )
        if self.known:
            p = self.definition()
            require(
                (self.view is None) == isinstance(p, RejectionMask),
                "model requires an unambiguous view or observation table",
            )
            if isinstance(p, Alignment):
                require(p.source.frame == self.frame, "local alignment frame mismatch")
        return self

    def check(self, blocks: Blocks) -> None:
        require(all(key in blocks for key in self.arrays), "missing model array")
        if not self.known:
            return
        p = self.definition()
        if isinstance(p, Motion):
            p.global_grid.check(blocks)
            if p.local_grid:
                p.local_grid.check(blocks)
        elif isinstance(p, Alignment) and p.residual is not None:
            p.residual.check(blocks)
        elif isinstance(p, Defocus):
            p.surface.check(blocks)
        elif isinstance(p, Weight | RejectionMask):
            p.check(blocks)


class QualityDefinition(Record):
    metric: Index
    definition: Name
    models: tuple[Name, ...] = ()
    views: tuple[Name, ...] = ()
    evidence: tuple[Name, ...] = ()


class Relation(Record):
    """An existing processing or representation change, never an execution grant."""

    operation: Name
    inputs: tuple[Name, ...] = Field(min_length=1)
    outputs: tuple[Name, ...] = Field(min_length=1)
    models: tuple[Name, ...] = ()
    effect: Name
    preservation: Literal["original", "exact", "incomplete", "unknown"]


class ModelSet(Record):
    format: Literal["wedge.models/1"] = "wedge.models/1"
    items: tuple[Model, ...] = Field(min_length=1)
    definitions: tuple[QualityDefinition, ...] = ()
    relationships: tuple[Relation, ...] = ()

    def lookup(self, model_id: str) -> Model:
        for item in self.items:
            if item.id == model_id:
                return item
        raise ValueError(f"unknown model ID {model_id}")

    def check(self, member: "Member") -> None:
        ids = {m.id for m in self.items}
        files = set(member.resources())
        by_view = {v.id: v for v in member.views}
        require(len(ids) == len(self.items), "duplicate model ID")
        require(
            len({q.metric for q in self.definitions}) == len(self.definitions),
            "duplicate metric definition",
        )
        for item in self.items:
            require(set(item.evidence) <= files, "unknown model evidence role")
            require(item.view is None or item.view in by_view, "unknown model view")
            if not item.known:
                continue
            p = item.definition()
            if isinstance(p, RejectionMask):
                require(
                    any(
                        t.block == p.observations and t.frame == item.frame
                        for t in member.tracks
                    ),
                    "rejection mask needs the original tracks and frame",
                )
                continue
            assert item.view is not None
            v = by_view[item.view]
            if isinstance(p, Tilt):
                require(
                    v.nominal_deg == p.nominal_deg, "nominal tilt differs from source"
                )
            if isinstance(p, Motion):
                require(v.frames is not None, "trajectory needs frame identities")
            grids: tuple[Grid | None, ...] = ()
            if isinstance(p, Motion):
                grids = (p.global_grid, p.local_grid)
            if isinstance(p, Defocus):
                grids = (p.surface,)
            for grid in grids:
                if grid is not None and grid.time_unit in ("frame", "group"):
                    require(v.frames is not None, "time grid needs frame identities")
                    assert v.frames is not None
                    count = (
                        v.frames.count if grid.time_unit == "frame" else v.frames.groups
                    )
                    require(
                        grid.time.domain[1] <= count - 1,
                        "model beyond available frame or group",
                    )
            if (
                isinstance(p, Alignment)
                and member.frame
                and p.source.frame == member.frame.name
            ):
                require(
                    p.source.xy == member.frame.xy, "model source dimensions disagree"
                )
        for q in self.definitions:
            require(
                q.metric < len(member.metrics)
                and set(q.views) <= by_view.keys()
                and set(q.models) <= ids
                and set(q.evidence) <= files,
                "unknown quality definition reference",
            )
        for r in self.relationships:
            require(
                set(r.inputs + r.outputs) <= files
                and set(r.models) <= ids
                and not set(r.inputs) & set(r.outputs),
                "invalid processing relationship",
            )
