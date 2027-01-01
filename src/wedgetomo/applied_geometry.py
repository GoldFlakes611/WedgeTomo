"""Explicit forward geometry for already resampled pixels without the raw stack."""

from typing import Literal

import numpy as np
from pydantic import Field

from . import fields, intake_records
from . import science as s
from .bundle import parse_json
from .geometry import require
from .measured import Angle, Name, Pair, Positive, Record, Sha, Transform
from .native_input import Files, _selected

PROFILE = "wedge-applied-1"
TABLE = "applied.json"


class Local(Record):
    """The serialized array has dimensions Y, X, XY, with XY components in Å."""

    basis: Literal["bilinear"]
    domain: Literal["source-centered-A"]
    start_A: Pair
    step_A: tuple[Positive, Positive]
    values_A: tuple[tuple[Pair, ...], ...]


class Row(Record):
    view: Name
    plane_sha256: Sha
    angle_deg: Angle
    rigid: Transform
    local: Local | None


class Table(Record):
    format: Literal["wedge.applied/1"]
    series: Name
    direction: Literal["source-to-aligned-centered-px"]
    order: Literal["rotate-then-shift-plus-source-field"]
    original_sha256: Sha
    aligned_sha256: Sha
    xy: tuple[int, int]
    pitch_A: Positive
    interpolation: Name
    views: tuple[Row, ...] = Field(min_length=1)


def recover(
    m: s.Member, files: Files, blocks: dict[str, fields.Block] | None
) -> s.Member:
    """Inspect historical mappings on an equal-pitch, unchanged XY grid."""
    files.exact((TABLE,))
    raw = files.read(TABLE)
    parse_json(raw.decode("utf8"))
    doc = Table.model_validate_json(raw)
    target = m.frame
    assert target and m.aligned
    require(
        doc.series == m.series
        and doc.xy == target.xy
        and doc.pitch_A == target.angpix
        and doc.aligned_sha256 == m.resources()[m.aligned].sha256
        and doc.original_sha256 != doc.aligned_sha256,
        "applied table needs distinct original and aligned identities on the declared grid",
    )
    source = target.model_copy(update={"name": "original"})
    rows = {}
    arrays = {}
    for view, row in zip(_selected(m), doc.views, strict=True):
        require(
            (row.view, row.plane_sha256, row.angle_deg)
            == (view.id, view.plane_sha256, view.effective_deg),
            f"applied mapping does not match {view.id}",
        )
        field = None
        if row.local:
            grid = row.local
            values = np.asarray(grid.values_A, dtype="<f8")
            require(
                values.ndim == 3 and values.shape[2] == 2,
                "expected rectangular Y, X, XY displacement array",
            )
            block = fields.Block.pack(values, ("y", "x", "xy"), "Å")
            arrays[block.spec.id] = block
            field = fields.Displacement(
                block=block.spec.id,
                start_A=grid.start_A,
                step_A=grid.step_A,
                shape_yx=(values.shape[0], values.shape[1]),
            )
        mapping = fields.Mapping(
            source=source, target=target, rigid=row.rigid, local=field
        )
        rows[view.id] = view.model_copy(
            update=dict(transform=mapping, transform_state="known")
        )
    if blocks is not None:
        blocks.update(arrays)
    treatment = s.Treatment(
        operation="resample",
        state="applied",
        model=doc.interpolation,
        evidence=files.resource(TABLE).role,
        settings=(s.Setting(name="original_sha256", value=doc.original_sha256),),
    )
    gaps = tuple(g for g in m.gaps if g != intake_records.NO_TRANSFORMS) + (
        "Only resampled pixels supplied. Original stack unavailable",
    )
    result = s.Member.model_validate(
        m.model_copy(
            update=dict(
                frame=source,
                views=tuple(rows.get(v.id, v) for v in m.views),
                history=(*m.history, treatment),
                gaps=gaps,
            )
        )
    )
    result.check_blocks(arrays)
    return result
