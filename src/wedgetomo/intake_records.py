"""Convert explicit intake profiles to immutable member records, without I/O."""

from . import entry, falcon, maps
from . import science as s
from .fields import Detector, Mapping, projection
from .intake_pixels import MANIFEST, image_name, movie_name

NO_MOVIES = "Original movie frames and motion trajectories unavailable"
NO_TRANSFORMS = "Resampled projections only, original transforms unavailable"
HISTORICAL_VOLUME = "Historical corrections and reconstruction settings unverified"


def detector(
    series: str,
    source: entry.Eer,
    assets: tuple[s.Resource, ...],
    readout: falcon.Readout,
) -> s.Member:
    pitch = s.Sampling(angpix=source.pitch_A, origin="supplied", evidence=MANIFEST)
    acq = s.FalconAcquisition(
        readout=readout,
        sampling_note=source.sampling_note,
        detector_xy=falcon.XY,
        sampling=pitch,
        prepared=pitch,
        binning=1,
        nominal_axis_deg=None,
        metadata=MANIFEST,
    )
    return s.Member(
        series=series,
        stage="context",
        assets=assets,
        acquisition=acq,
        frame=Detector(name="native-detector", xy=falcon.XY, angpix=source.pitch_A),
        gaps=(
            "Detector exposure without tilt geometry",
            "Declared gain has not been applied",
            "Nominal exposure, event counts and header dose are distinct quantities",
        ),
    )


def _views(source: entry.Series, frame: Detector) -> tuple[s.Exposure, ...]:
    ranks = {
        v.id: i
        for i, v in enumerate(sorted(source.views, key=lambda item: item.tilt_deg))
    }
    planes = (
        {row.view: row.sha256 for row in source.planes}
        if isinstance(source, entry.Stack)
        else {}
    )
    rows = []
    for i, item in enumerate(source.views):
        movie = None
        label = None
        image = None
        plane = None
        transform = None
        projected = None
        if isinstance(source, entry.Movies):
            row = source.movies[i]
            label = row.file.path.rsplit("/", 1)[-1]
            movie = s.Frames(
                movie=movie_name(source, i),
                count=row.frames,
                uniform_e_A2=row.uniform_e_A2,
                dose_e_A2=row.doses_e_A2,
            )
        if isinstance(source, entry.Views):
            image = image_name(i)
            plane = source.images[i].plane_sha256
            label = source.images[i].file.path.rsplit("/", 1)[-1]
        if isinstance(source, entry.Stack):
            plane = planes.get(item.id)
        if isinstance(source, entry.Fitted):
            transform = Mapping(
                source=frame,
                target=Detector(
                    name="aligned", xy=source.target_xy, angpix=source.pitch_A
                ),
                rigid=source.transforms[i].rigid,
            )
        if isinstance(source, entry.Resampled | entry.Fitted):
            projected = projection(item.tilt_deg)
        rows.append(
            s.Exposure(
                id=item.id,
                exposure=item.id,
                acquisition=item.acquisition,
                section=i,
                tilt_order=ranks[item.id],
                nominal_deg=item.tilt_deg,
                effective_deg=item.tilt_deg,
                acquired_local=item.acquired_local,
                exclusion=item.exclusion,
                frames=movie,
                prior_e_A2=item.prior_e_A2,
                dose_e_A2=item.exposure_e_A2,
                dose_evidence=MANIFEST
                if item.exposure_e_A2 is not None or item.prior_e_A2 is not None
                else None,
                source_label=label,
                plane_sha256=plane,
                image=image,
                motion_state="absent" if movie else "unknown",
                transform=transform,
                transform_state="known"
                if transform
                else "unknown"
                if isinstance(source, entry.Resampled)
                else "absent",
                projection_A=projected,
            )
        )
    return tuple(rows)


def _series(
    name: str, source: entry.Series, assets: tuple[s.Resource, ...]
) -> s.Member:
    frame = Detector(
        name="aligned"
        if isinstance(source, entry.Resampled)
        else "detector"
        if isinstance(source, entry.Movies)
        else "prepared",
        xy=source.xy,
        angpix=source.pitch_A,
    )
    views = _views(source, frame)
    common = dict(
        series=name,
        assets=assets,
        views=views,
        frame=frame,
        projection_ids=source.selected,
        axis_deg=source.axis_deg,
        optics=source.optics,
    )
    if isinstance(source, entry.Movies):
        pitch = s.Sampling(angpix=source.pitch_A, origin="supplied", evidence=MANIFEST)
        acquisition = s.MovieAcquisition(
            encoding=source.encoding,
            sampling_note=source.sampling_note,
            oriented_gain_sha256=source.gain.oriented_sha256 if source.gain else None,
            detector_xy=source.xy,
            sampling=pitch,
            binning=1,
            prepared=pitch,
            nominal_axis_deg=source.axis_deg,
            metadata=MANIFEST,
        )
        return s.Member.model_validate(
            {
                **common,
                "stage": "movies",
                "acquisition": acquisition,
                "gain": source.gain.convention() if source.gain else None,
            }
        )
    assert isinstance(
        source, entry.Views | entry.Fitted | entry.Unaligned | entry.Resampled
    )
    history = []
    gaps = [NO_MOVIES]
    if source.gain_applied:
        history.append(
            s.Treatment(
                operation="gain",
                state="applied",
                model=source.preparation,
                evidence=MANIFEST,
            )
        )
        gaps.append("Historical gain settings unknown")
    history.append(
        s.Treatment(
            operation="motion",
            state="applied",
            model=source.preparation,
            evidence=MANIFEST,
        )
    )
    fit = None
    if isinstance(source, entry.Fitted):
        fit = s.Fit(
            model="supplied rigid per view",
            axis_deg=source.axis_deg,
            method=source.direction,
            producer=source.producer,
            transforms=MANIFEST,
        )
        history.append(
            s.Treatment(
                operation="alignment",
                state="estimated",
                model=fit.model,
                evidence=MANIFEST,
            )
        )
        gaps.append("Fitting observations unavailable")
    if isinstance(source, entry.Resampled):
        history.append(
            s.Treatment(
                operation="alignment",
                state="applied",
                model=source.producer,
                evidence=MANIFEST,
            )
        )
        if source.ctf_correction:
            history.append(
                s.Treatment(
                    operation="ctf",
                    state="applied",
                    model=source.ctf_correction,
                    evidence=MANIFEST,
                )
            )
        gaps.append(NO_TRANSFORMS)
    original = isinstance(source, entry.Unaligned | entry.Fitted)
    aligned = isinstance(source, entry.Resampled)
    ids = (
        tuple(p.view for p in source.planes) if isinstance(source, entry.Stack) else ()
    )
    return s.Member.model_validate(
        {
            **common,
            "stage": source.kind,
            "history": tuple(history),
            "fit": fit,
            "gaps": tuple(gaps),
            "stack": "stack.mrc" if original else None,
            "stack_ids": ids if original else (),
            "aligned": "aligned.mrc" if aligned else None,
            "aligned_ids": ids if aligned else (),
        }
    )


def regular(
    data: entry.Request, assets: tuple[s.Resource, ...], density: maps.Density | None
) -> s.Member:
    source = data.source
    if isinstance(source, entry.Series):
        return _series(data.series, source, assets)
    if not isinstance(source, entry.Volume) or not density:
        raise ValueError("missing inspected map")
    grid = density.grid
    base = (
        _series(data.series, source.projections, assets) if source.projections else None
    )
    volume = s.Volume(
        asset="volume.mrc",
        shape_xyz=grid.shape_xyz,
        voxel_A=(grid.angpix,) * 3,
        origin_A=grid.origin_A,
        algorithm=source.algorithm,
        filter=source.filter,
        producer=source.producer,
        weighting=source.weighting,
        included=source.included,
        parents=(source.parent_sha256,) if source.parent_sha256 else (),
    )
    gaps = base.gaps if base else ("No linked projections",)
    return s.Member.model_validate(
        {
            **(base.model_dump() if base else {}),
            "series": data.series,
            "assets": assets,
            "stage": "volume",
            "volume": volume,
            "density": density,
            "gaps": (
                *gaps,
                HISTORICAL_VOLUME,
            ),
        }
    )
