"""Synthetic canonical records with an excluded repeat and a nonuniform local model."""

import hashlib

import numpy as np

from wedgetomo import science as s
from wedgetomo.fields import Block, Detector, Displacement, Mapping, projection
from wedgetomo.measured import Transform


def sha(label):
    return hashlib.sha256(label.encode()).hexdigest()


def resource(role, kind, series="s1"):
    path = f"{series}/{role}.mrc"
    return s.Resource(role=role, path=path, kind=kind, sha256=sha(path))


def fitted(series="s1", offset=0.0, local=True):
    source = Detector(name="raw", xy=(65, 64), angpix=2.5)
    target = Detector(name="aligned", xy=(65, 64), angpix=2.5)
    y, x = np.indices((3, 4))
    knots = np.stack([y * x + offset, x * x - y], axis=-1).astype("<f8") / 10
    field = Block.pack(knots, ("y", "x", "xy"), "Å")
    motion = Block.pack(
        np.array([[[[0.22, 0.39]]], [[[0.31, -0.7]]]]), ("time", "y", "x", "xy"), "Å"
    )
    observations = Block.pack(
        np.array([[0.0, 0.0, 7, 17, 0.9], [0.0, 1.0, 5.5, 19, 0.85]]),
        ("observation", "column"),
        "index,index,px,px,fraction",
    )
    refs = (motion, observations, field) if local else (motion, observations)
    blocks = {b.spec.id: b for b in refs}
    transform = Mapping(
        source=source,
        target=target,
        rigid=Transform(
            matrix=(0.8, -0.6, 0.6, 0.8), shift_px=(0.125 + offset, -1.375)
        ),
        local=Displacement(
            block=field.spec.id, start_A=(-90, -80), step_A=(60, 80), shape_yx=(3, 4)
        )
        if local
        else None,
    )
    views = []
    for i, (acq, tilt, prior, dose) in enumerate(
        ((1, -15, 0.0, 1.0), (3, 10, 2.5, 1.25), (2, 10, 1.0, 1.5))
    ):
        views.append(
            s.Exposure(
                id=f"v{i}",
                exposure=f"e{i}",
                acquisition=acq,
                section=i,
                tilt_order=i,
                nominal_deg=tilt,
                effective_deg=tilt,
                exclusion="retake" if i == 2 else None,
                frames=s.Frames(
                    movie=f"movie{i}",
                    count=7,
                    group_size=4,
                    dose_e_A2=(dose * 4 / 7, dose * 3 / 7),
                ),
                prior_e_A2=prior,
                dose_e_A2=dose,
                projection_A=projection(tilt),
                transform=transform if i != 2 else None,
                transform_state="known" if i != 2 else "absent",
                motion=s.Trajectory(
                    block=motion.spec.id,
                    basis="samples",
                    boundary="discrete",
                    knots_tyx=(2, 1, 1),
                    origin_txy=(0, 0, 0),
                    step_txy=(1, 1, 1),
                ),
                motion_state="known",
                focus=s.Focus(
                    u_A=11400,
                    v_A=12800,
                    azimuth_deg=35,
                    phase_rad=0.1,
                    gradient_A_per_A=(0.1, 0),
                    evidence="log",
                ),
            )
        )
    assets = tuple(
        resource(k, kind, series)
        for k, kind in [("orig", "stack"), ("log", "native"), ("gain", "gain")]
    )
    return s.Member(
        series=series,
        stage="fitted",
        assets=assets,
        views=tuple(views),
        frame=source,
        gain=s.Gain(
            asset="gain",
            operation="multiply",
            transpose=False,
            flip_x=True,
            flip_y=False,
        ),
        optics=s.Optics(
            voltage_kV=300, cs_mm=2.7, amplitude_contrast=0.08, defocus_hand="positive"
        ),
        stack="orig",
        stack_ids=("v2", "v1", "v0"),
        axis_deg=0,
        tracks=(
            s.Tracks(
                block=observations.spec.id,
                kind="bead",
                track_ids=("b1",),
                view_ids=("v0", "v1"),
                frame="raw",
                confidence=True,
                residual="2D reprojection norm",
            ),
        ),
        history=(
            s.Treatment(operation="gain", state="applied", model="calibration"),
            s.Treatment(operation="motion", state="applied", model="global"),
            s.Treatment(operation="ctf", state="estimated", model="fit"),
            s.Treatment(
                operation="dose",
                state="requested",
                model="exponential",
                branch="weighted",
            ),
        ),
        metrics=(
            s.Metric(
                name="residual",
                value=0.4,
                unit="Å",
                population="bead observations",
                count=2,
                method="RMS",
            ),
        ),
    ), blocks


def provenance(revision="d" * 32, attempt="c" * 32):
    return s.Provenance(
        source=s.Source(project="a" * 32, job=2, revision=revision, attempt=attempt),
        execution=s.Execution(
            operation="align",
            adapter="example/1",
            producer="calibration",
            builds=(
                s.Build(name="calibration", version="1.0", sha256=sha("executable")),
            ),
            environment_sha256=sha("environment"),
            effective=(s.Setting(name="bin", value=1),),
            resources=(s.Setting(name="threads", value=1),),
            commands=(s.Command(program="fit", arguments=("input.mrc",)),),
            verdict="fully-supported",
        ),
        pins=(s.Pin(role="stack", revision="b" * 32, sha256=sha("parent")),),
        outputs=(resource("evidence", "native"),),
        missing=(s.Missing(series="s3", code="INPUT_MISSING", reason="missing stack"),),
    )
