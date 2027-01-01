"""Rigid Warp motion averages as a separate RELION 5 extraction source.

The Warp stack STAR describes already centred particles. Use the original
tilt fit, detector shifts and motion averages for a new extraction.
"""

from __future__ import annotations

from pathlib import Path

from . import sta_files, sta_jobs, sta_native, sta_sampling, sta_warp_export, storage
from . import sta_relion as r
from . import sta_warp as w
from .capacity import MIB
from .geometry import require
from .recipes import AnalysisRequest

TABLE = "Detector/tomograms.star"
LOCAL = "Detector/views.star"


def tables(state: w.State) -> tuple[r.Row, list[r.Row], dict[str, str]]:
    fit = state.geometry
    if not fit or not state.frame or not state.map:
        raise ValueError("complete Warp tilt fitting and reconstruction first")
    cal = state.acquisition.calibration
    require(
        all(n % 2 == 0 for n in state.grid_xyz)
        and all(n >= 8 and n % 2 == 0 for n in state.acquisition.grid_xy),
        "2× detector reduction requires even Warp detector and specimen dimensions",
    )
    require(
        len(fit.active) >= 2
        and tuple(row.source.id for row in fit.rows) == state.order,
        "require at least two active projections in registered Warp order",
    )
    # Both applications centre the specimen at N/2. Warp adds rotated Z
    # to defocus for noflip. Tomogram::getCtf adds hand * Z in angstroms.
    # Do not substitute the hand label of an already extracted virtual stack.
    header = dict(
        TomoName=state.series,
        TomoTiltSeriesStarFile=LOCAL,
        TomoTiltSeriesPixelSize=str(cal.pitch_A * 2),
        MicrographOriginalPixelSize=str(cal.pitch_A),
        TomoImportFractionalDose=str(cal.dose_e_A2),
        TomoHand="-1" if fit.inverted else "1",
        Voltage=str(cal.voltage_kV),
        AmplitudeContrast=str(cal.amplitude_contrast),
        SphericalAberration=str(cal.spherical_aberration_mm),
        OpticsGroupName=state.series,
    )
    for axis, n in zip("XYZ", state.grid_xyz, strict=True):
        header["TomoSize" + axis] = str(n // 2)
    rows = []
    planes = {}
    x, y = fit.level_deg
    for i, view in enumerate(fit.active):
        key = view.source.id
        src = w.frame_paths(key, image=True)[1]
        require(
            state.tree.need(src, "view").sha256 == view.source.plane_sha256,
            f"{key}: link the matching calibrated average",
        )
        name = f"Detector/views/{i:05d}.mrc"
        planes[src] = name
        values = dict(
            TomoNominalStageTiltAngle=view.source.nominal_deg,
            TomoNominalTiltAxisAngle=view.source.axis_deg,
            TomoXTilt=x,
            TomoYTilt=-view.tilt_deg - y,
            TomoZRot=view.axis_deg,
            TomoXShiftAngst=view.offset_A[0],
            TomoYShiftAngst=view.offset_A[1],
            **sta_warp_export.optical_values(view),
        )
        rows.append(
            dict(MicrographName=name, **{k: r.scalar(v) for k, v in values.items()})
        )
    require(len(planes) == len(rows), "ambiguous detector plane association")
    return header, rows, planes


def prepare(root: Path, state: w.State, req: AnalysisRequest) -> sta_jobs.Step:
    spec = sta_sampling.Sampling.model_validate_json(storage.encode(req.settings))
    header, rows, planes = tables(state)
    assert state.geometry and state.frame
    ids = [v.source.id for v in state.geometry.active]
    revision = state.frame.reconstruction
    shape = state.acquisition.grid_xy
    width, height = shape
    output = (width // 4 * 2, height // 4 * 2)
    pitch = state.acquisition.calibration.pitch_A
    history = (*state.history, "detector-bin2")
    inputs = list(planes)

    def run(work: sta_files.Work) -> r.Dataset:
        work.bind(state.tree, inputs)
        for source, out in planes.items():
            sta_sampling.reduce_plane(work, source, out, "view", shape, pitch, 12)
        r.write(work.path / TABLE, r.loop("global", [header]))
        r.write(work.path / LOCAL, r.loop(state.series, rows))
        for name in (TABLE, LOCAL):
            work.collect(name, "table")
        return r.Dataset(
            tree=work.tree,
            origin="Warp motion averages and rigid tilt fit",
            tomograms=TABLE,
            frames={state.series: r.frame(header, revision)},
            history=history,
            detector=r.Detector(
                prior_dose_weighted=False,
                ctf_corrected=False,
                evidence="Warp motion averages with within-movie weighting only",
            ),
            provenance=dict(
                reconstruction=revision,
                projection_ids=list(ids),
                detector_planes=dict(planes),
                calibration=spec.model_dump(mode="json"),
                hand=header["TomoHand"],
                applied_to_views=[
                    "frame motion",
                    "within-movie dose weighting",
                    "detector-bin2",
                ],
                pending=["tilt CTF", "prior tilt dose weighting"],
                origin="N/2 in specimen and detector, camera shifts in Angstroms",
            ),
            next_operations=("relion-extract",),
        )

    return sta_native.step(
        dict(
            blocked=state.tree.preview(root, inputs),
            projection_ids=ids,
            input_xy=list(shape),
            output_xy=list(output),
            output_pitch_A=2 * pitch,
            edge_crop_each_side=[width % 4 // 2, height % 4 // 2],
            filter=spec.filter,
            reason=spec.reason,
            applied=list(history),
            next=["relion-extract"],
            defocus_hand=header["TomoHand"],
        ),
        [],
        run,
        retained=4 * MIB + len(rows) * (1024 + 4 * output[0] * output[1]),
        memory=256 * MIB + width * height * 48,
    )
