"""Selective, offline field access and physical evaluation of named models."""

import math
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import JsonValue

from . import dictionary, metadata, models, snapshot
from .geometry import require
from .measured import Name, Record
from .model_record import Model, Uncertainty
from .science import Source
from .storage import transaction

if TYPE_CHECKING:
    from .recovery import Reconstruction


def reconstruction(
    root: Path,
    revision: str,
    series: str,
    *,
    operation: str | None = None,
    branch: str | None = None,
    convention: Literal["start", "midpoint", "end"] = "end",
) -> "Reconstruction":
    """Read the selected density, correction state and complete exposure ledger."""
    from .recovery import inspect

    return inspect(
        root,
        revision,
        series,
        operation=operation,
        branch=branch,
        convention=convention,
    )


class Value(Record):
    format: Literal["wedge.field-value/1"] = "wedge.field-value/1"
    field: dictionary.Field
    source: Source
    origin: Source
    series: Name
    schema_id: Name
    view: Name | None
    model: Name | None
    value: JsonValue
    validity: Literal["recorded", "missing", "unknown", "unsupported"]
    reason: str | None
    uncertainty: Uncertainty | None
    excluded: str | None
    evidence: tuple[Name, ...]
    validation: Literal["header and selected member, no array or asset audit"] = (
        "header and selected member, no array or asset audit"
    )


class Evaluation(Record):
    format: Literal["wedge.model-value/1"] = "wedge.model-value/1"
    source: Source
    origin: Source
    series: Name
    model: Model
    inputs: dict[str, float]
    results: dict[str, JsonValue]
    loaded_blocks: int
    validation: Literal["selected model and referenced arrays"] = (
        "selected model and referenced arrays"
    )


def _select(
    path: Path,
    series: str,
    revision: str | None,
    expected: str | None,
    model_id: str | None = None,
) -> snapshot.Selected:
    if revision is None:
        return snapshot.select(path, series, model_id=model_id, expected=expected)
    require(expected is None, "use the snapshot path to check an external SHA-256")
    with transaction(path, reading=True) as db:
        return metadata.select(db, revision, series, model_id=model_id)


def _json(value: object) -> JsonValue:
    if isinstance(value, Record):
        return value.model_dump(mode="json")
    if isinstance(value, tuple | list):
        return [_json(v) for v in value]
    if isinstance(value, dict):
        return {k: _json(v) for k, v in value.items()}
    if isinstance(value, str | float | int | bool) or value is None:
        return value
    raise ValueError("field does not have a JSON representation")


def field(
    path: Path,
    series: str,
    key: str,
    *,
    view: str | None = None,
    model_id: str | None = None,
    revision: str | None = None,
    expected: str | None = None,
) -> Value:
    """Query a snapshot, or the project database when a revision is supplied."""
    if key not in dictionary.BY_KEY:
        raise ValueError(f"unknown scientific field {key}")
    spec = dictionary.BY_KEY[key]
    require(
        (view is not None) == (spec.scope == "view"),
        "provide --view only and always for view fields",
    )
    require(
        (model_id is not None) == (spec.scope == "model"),
        "provide --model only and always for model fields",
    )
    selected = _select(path, series, revision, expected)
    m = selected.member
    origin = selected.header.provenance
    obj: object = m if spec.scope == "series" else origin
    model = None
    if model_id is not None:
        if m.models is None:
            raise ValueError("no advanced models for this series")
        model = m.models.lookup(model_id)
        require(
            key not in dictionary.FAMILY or dictionary.FAMILY[key] == model.family,
            "field does not belong to this model family",
        )
        obj = model
        view = model.view
    exposure = next((v for v in m.views if v.id == view), None)
    if view is not None:
        require(exposure is not None, "unknown view ID")
        if spec.scope == "view":
            obj = exposure
    for part in spec.path.split("."):
        obj = getattr(obj, part, None)
    if key == "native.records":
        obj = tuple(a for a in m.assets if a.kind in ("native", "metadata", "tracks"))
    validity: Literal["recorded", "missing", "unknown", "unsupported"] = "recorded"
    reason = None
    roles: tuple[str, ...] = ()
    if model:
        roles = model.evidence
    elif key.startswith("optics.") and exposure and exposure.focus:
        roles = (exposure.focus.evidence,)
    if model is not None and not model.known:
        validity = "unsupported"
        reason = f"Unknown {model.family}/{model.revision}. Parameters preserved for inspection only."
    elif obj is None and key != "series.exclusion":
        validity = "missing"
        reason = f"{spec.path} was not supplied in this {m.stage} record."
        if m.gaps:
            reason += " Reported gaps include " + ", ".join(m.gaps) + "."
    elif obj == "unknown":
        validity = "unknown"
        reason = "Source explicitly records an unknown value."
    return Value(
        field=spec,
        source=origin.source,
        origin=origin.transferred_from[0] if origin.transferred_from else origin.source,
        series=m.series,
        schema_id=m.schema_id,
        view=view,
        model=model_id,
        value=_json(obj),
        validity=validity,
        reason=reason,
        uncertainty=model.uncertainty if model else None,
        excluded=exposure.exclusion if exposure else None,
        evidence=roles,
    )


def evaluate(
    path: Path,
    series: str,
    model_id: str,
    at: tuple[float, ...],
    *,
    inverse: bool = False,
    revision: str | None = None,
    expected: str | None = None,
) -> Evaluation:
    """Evaluate only the specified model in its own coordinate system."""
    selected = _select(path, series, revision, expected, model_id)
    m = selected.member
    assert m.models is not None
    model = m.models.lookup(model_id)
    return evaluate_selected(selected, model, at, inverse=inverse)


def evaluate_selected(
    selected: snapshot.Selected,
    model: Model,
    at: tuple[float, ...],
    *,
    inverse: bool = False,
) -> Evaluation:
    require(
        type(inverse) is bool
        and all(type(x) in (float, int) and math.isfinite(x) for x in at),
        "expected finite coordinates",
    )
    origin = selected.header.provenance
    member = selected.member
    require(
        member.models is not None and member.models.lookup(model.id) == model,
        "model does not belong to this member",
    )
    p = model.definition()
    blocks = selected.blocks
    require(not inverse or isinstance(p, models.Alignment), "model has no inverse")

    def inputs(*keys: str) -> dict[str, float]:
        require(len(keys) == len(at), f"expected coordinates {', '.join(keys)}")
        return dict(zip(keys, at, strict=True))

    out: dict[str, JsonValue]
    if isinstance(p, models.Alignment):
        args = inputs("u_px", "v_px")
        uv = at[0], at[1]
        x, y = p.inverse(uv) if inverse else p.forward(blocks, uv)
        out = dict(
            u_px=x,
            v_px=y,
            frame=p.source.frame if inverse else p.target.frame,
            direction="inverse" if inverse else "forward",
        )
    elif isinstance(p, models.Motion):
        args = inputs("x_A", "y_A", p.global_grid.time_unit)
        x, y = p.displacement(blocks, (at[0], at[1]), at[2])
        out = dict(dx_A=x, dy_A=y, convention="add-to-raw")
    elif isinstance(p, models.Defocus):
        args = inputs("x_A", "y_A", p.surface.time_unit, "azimuth_deg")
        u, v = p.surface.at(blocks, (at[0], at[1]), at[2])
        out = dict(
            u_A=u,
            v_A=v,
            phase_rad=p.phase_rad,
            azimuth_deg=p.azimuth_deg,
            directional_A=p.directional_A(blocks, (at[0], at[1]), at[2], at[3]),
        )
    elif isinstance(p, models.Tilt):
        args = inputs("x_A", "y_A", "z_A")
        x, y = p.project((at[0], at[1], at[2]))
        out = dict(x_A=x, y_A=y, refined_deg=p.refined_deg)
    elif isinstance(p, models.Weight):
        args = inputs("frequency_inv_A")
        out = dict(weight=p.at(blocks, at[0]), state=p.state, branch=p.branch)
    else:
        args = inputs("observation")
        i = int(at[0])
        rows = blocks[p.observations].decode()
        require(i == at[0] and 0 <= i < len(rows), "invalid observation index")
        track = member.mask_tracks(p.observations, model.frame)
        track.check(blocks[p.observations])
        point = rows[i].astype(float)
        out = dict(
            rejected=bool(blocks[p.flags].decode()[i]),
            reason=dict(p.reasons).get(i),
            track=track.track_ids[int(point[0])],
            view=track.view_ids[int(point[1])],
            u_px=float(point[2]),
            v_px=float(point[3]),
        )
    return Evaluation(
        source=origin.source,
        origin=origin.transferred_from[0] if origin.transferred_from else origin.source,
        series=member.series,
        model=model,
        inputs=args,
        results=out,
        loaded_blocks=len(blocks),
    )
