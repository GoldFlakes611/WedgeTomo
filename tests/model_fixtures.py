"""Synthetic extension with separate fit evidence and explicit source coordinates."""

import numpy as np
from science_fixtures import fitted, provenance

from wedgetomo import models as m
from wedgetomo import science, snapshot
from wedgetomo.fields import Block
from wedgetomo.interpolation import Axis
from wedgetomo.model_record import (
    Model,
    ModelSet,
    QualityDefinition,
    Relation,
    Uncertainty,
)


def advanced(name="s1", offset=0.0, *, future=False):
    base, blocks = fitted(name, offset, local=False)

    def pack(a, axes, unit):
        block = Block.pack(a, axes, unit)
        blocks[block.spec.id] = block
        return block.spec.id

    def model(key, params, view="v0", frame="raw"):
        return Model.make(
            key,
            params,
            producer="synthetic-fit",
            build="1.0",
            view=view,
            frame=frame,
            evidence=("log",),
            uncertainty=Uncertainty(
                value=0.01, unit="Å", meaning="one standard deviation"
            )
            if key == "local"
            else None,
        )

    xy = m.Plane(frame="raw", xy=(65, 64), principal_A=(2.0, 4.0), angle_deg=45.0)
    target = m.Plane(
        frame="refined", xy=(63, 67), principal_A=(1.0, 2.0), angle_deg=0.0
    )
    patch = pack(
        np.array(
            [
                [0.75 + offset, -1.0],
                [0.5, -0.25],
                [0, 0.125],
                [0.5, 0],
                [0.5, -0.25],
                [0.125, -0.125],
            ]
        ),
        ("term", "xy"),
        "Å",
    )
    local = m.Patch(
        coefficients=patch,
        origin_A=(1.0, 1.0),
        scale_A=(2.0, 4.0),
        x_domain_A=(-30.0, 50.0),
        y_domain_A=(-40.0, 24.0),
    )
    alignment = m.Alignment(
        source=xy,
        target=target,
        matrix=(0.8, -0.6, 0.6, 0.8),
        pivot_A=(2.0, -1.0),
        offset_A=(0.25, 1.0),
        residual=local,
    )
    motion = pack(
        np.array([[[[1.25, 5.0]]], [[[2.0, -3.0]]], [[[3.0, 7.0]]]]),
        ("time", "y", "x", "xy"),
        "Å",
    )
    constant = Axis(knots=(0.0,), domain=(-128.0, 128.0), basis="constant")
    time = Axis(knots=(0.0, 3.0, 6.0), domain=(0.0, 6.0), basis="natural-cubic")
    trajectory = m.Motion(
        global_grid=m.Grid(
            block=motion,
            components="xy",
            x_A=constant,
            y_A=constant,
            time=time,
            time_unit="frame",
        ),
        direction="add-to-raw",
    )
    y, x = np.meshgrid([-11.0, 13.0], [-16.0, 0.0, 17.0], indexing="ij")
    focus = pack(
        np.stack([11400 + x - 0.25 * y, 12800 + 0.5 * x + y], axis=-1)[None],
        ("time", "y", "x", "UV"),
        "Å",
    )

    def linear(*knots):
        return Axis(knots=knots, domain=(knots[0], knots[-1]), basis="linear")

    defocus = m.Defocus(
        surface=m.Grid(
            block=focus,
            components="UV",
            x_A=linear(-16.0, 0.0, 17.0),
            y_A=linear(-11.0, 13.0),
            time=Axis(knots=(0.0,), domain=(0.0, 0.0), basis="constant"),
            time_unit="static",
        ),
        azimuth_deg=35.0,
        phase_rad=0.1,
    )
    flags = pack(np.array([0, 1], dtype="u1"), ("observation",), "rejected")
    mask = m.RejectionMask(
        observations=base.tracks[0].block, flags=flags, reasons=((1, "outlying point"),)
    )
    weights = pack(np.array([1.0, 0.75, 0.25], dtype="<f4"), ("frequency",), "fraction")
    weight = m.Weight(
        frequency_inv_A=linear(0.0, 0.125, 0.5),
        values=weights,
        state="requested",
        branch="weighted",
    )
    tilt = m.Tilt(
        nominal_deg=-15.0,
        refined_deg=-14.75,
        axis_deg=2.0,
        roll_deg=-3.0,
        offset_A=(0.1, -0.25),
    )
    fit = model("local", alignment)
    if future:
        fit = Model.model_validate(
            {
                **fit.model_dump(),
                "revision": 9,
                "parameters": {**fit.parameters, "uninterpreted_nodes": [3.25, 1.5]},
            }
        )
    models = ModelSet(
        items=(
            fit,
            model("path", trajectory),
            model("focus", defocus),
            model("mask", mask, None),
            model("weights", weight),
            model("refined", tilt, frame="specimen"),
        ),
        definitions=(
            QualityDefinition(
                metric=0,
                definition="RMS distance over both pre-rejection marker observations",
                views=("v0", "v1"),
                models=("mask",),
                evidence=("log",),
            ),
        ),
        relationships=(
            Relation(
                operation="fit",
                inputs=("orig",),
                outputs=("log",),
                models=("local", "mask"),
                effect="Retain initial rigid fit and separate refined model",
                preservation="original",
            ),
        ),
    )
    result = science.Member.model_validate(
        {**base.model_dump(), "schema_id": "wedge.series/2", "models": models}
    )
    return result, blocks


def example(*, future=False):
    a, x = advanced(future=future)
    b, y = advanced("s2", 0.17)
    return snapshot.Snapshot.freeze(provenance(), (a, b), {**x, **y})
