"""Check which original intake fields are still implied by a partial snapshot.

The result is an in-memory consistency check. It is never stored as a
replacement intake document, used as evidence of the initial exclusions
or taken to establish the provenance of a missing file.
"""

from . import entry
from . import science as s
from .geometry import require
from .intake_pixels import MANIFEST
from .storage import Record, encode


def represented(m: s.Member) -> entry.Request:
    """Use the normal intake validator and reader on the retained evidence."""
    files = m.resources()

    def original(role: str | None) -> Record:
        if not role or role not in files:
            raise ValueError("missing original projection or detector identity")
        asset = files[role]
        if not asset.origin or asset.sha256 != asset.origin.sha256:
            raise ValueError("missing original pixel source")
        return asset.origin.model_dump()

    def series() -> Record:
        if not m.frame:
            raise ValueError("missing original detector frame")
        acq = m.acquisition
        movies = isinstance(acq, s.MovieAcquisition)
        data: Record = dict(
            xy=acq.detector_xy if movies and acq else m.frame.xy,
            pitch_A=acq.sampling.angpix if movies and acq else m.frame.angpix,
            # Prepared view notes live only in intake.json. The member has
            # no such field. This placeholder never enters the comparison.
            sampling_note="unavailable",
            axis_deg=m.axis_deg,
            optics=m.optics.model_dump(),
            views=[
                dict(
                    id=v.id,
                    acquisition=v.acquisition,
                    section=v.section,
                    tilt_deg=v.nominal_deg,
                    exclusion=v.exclusion,
                    prior_e_A2=v.prior_e_A2,
                    exposure_e_A2=v.dose_e_A2,
                    acquired_local=v.acquired_local,
                )
                for v in m.views
            ],
        )
        if isinstance(acq, s.MovieAcquisition):
            data.update(
                kind="movies",
                encoding=acq.encoding,
                sampling_note=acq.sampling_note,
                gain=None
                if not m.gain
                else dict(
                    file=original(m.gain.asset),
                    oriented_sha256=acq.oriented_gain_sha256,
                    **m.gain.model_dump(exclude={"asset", "order"}),
                ),
                movies=[
                    dict(
                        view=v.id,
                        file=original(v.frames.movie),
                        frames=v.frames.count,
                        uniform_e_A2=v.frames.uniform_e_A2,
                        doses_e_A2=v.frames.dose_e_A2,
                    )
                    for v in m.views
                    if v.frames
                ],
            )
            return data

        historical = {t.operation: t.model for t in m.history if t.evidence == MANIFEST}
        data.update(
            encoding="mrc2014-f32",
            state="motion-corrected-unweighted-no-ctf",
            gain_applied="gain" in historical,
            preparation=historical.get("motion"),
        )
        if any(v.image for v in m.views):
            data.update(
                kind="views",
                images=[
                    dict(view=v.id, file=original(v.image), plane_sha256=v.plane_sha256)
                    for v in m.views
                ],
            )
            return data
        data.update(
            file=original(m.stack or m.aligned),
            planes=[
                dict(view=v.id, sha256=v.plane_sha256)
                for v in m.views
                if v.id in (m.stack_ids or m.aligned_ids)
            ],
        )
        if m.fit and m.fit.transforms == MANIFEST:
            transforms = [v.transform for v in m.views if v.transform]
            if not transforms:
                raise ValueError("missing fitted source geometry")
            data.update(
                kind="fitted",
                direction=m.fit.method,
                producer=m.fit.producer,
                source_sha256=data["file"]["sha256"],
                target_xy=transforms[0].target.xy,
                transforms=[
                    dict(view=v.id, rigid=v.transform.rigid.model_dump())
                    for v in m.views
                    if v.transform
                ],
            )
        elif m.aligned and not m.stack:
            data.update(
                kind="resampled",
                frame="aligned-y-axis",
                producer=historical.get("alignment"),
                ctf_correction=historical.get("ctf"),
                state="motion-corrected-unweighted-ctf-applied"
                if "ctf" in historical
                else "motion-corrected-unweighted-no-ctf",
            )
        else:
            data.update(kind="unaligned")
        return data

    acq = m.acquisition
    volume = m.volume
    if isinstance(acq, s.FalconAcquisition):
        info = acq.readout
        source: Record = dict(
            kind="eer",
            encoding="falcon4-65001-native",
            file=original(info.movie),
            sampling_note=acq.sampling_note,
            pitch_A=info.pitch_A,
            expected_frames=info.header.frame_count,
            group_size=info.group_size,
            nominal_e_A2=info.nominal_e_A2,
            allocation=info.allocation,
        )
    elif volume and volume.asset == "volume.mrc":
        source = dict(
            kind="volume",
            file=original(volume.asset),
            axes="XYZ",
            origin_A=volume.origin_A,
            pitch_A=volume.voxel_A[0],
            shape_xyz=volume.shape_xyz,
            projections=series() if m.aligned else None,
            parent_sha256=volume.parents[0] if volume.parents else None,
            included=volume.included,
            algorithm=volume.algorithm,
            filter=volume.filter,
            producer=volume.producer,
            weighting=volume.weighting,
        )
    else:
        source = series()
    require(MANIFEST in files, "missing intake identity")
    record: Record = dict(format="wedge.intake/1", series=m.series, source=source)
    partners = [k for k in files if k.startswith("native-")]
    if partners:
        profile = partners[0].removeprefix("native-").rsplit("-", 1)[0]
        if profile in ("imod-xf-5.1.12", "warp-motion-2.0.0dev41"):
            views = [v.id for v in m.views]
        elif profile == "warp-ctf-2.0.0dev41":
            views = [v.id for v in m.views if v.focus]
        else:
            views = list(m.stack_ids or m.aligned_ids)
        # A later exclusion must not change the original native table's order.
        # These rows are a reconstruction for comparison, never a new source.
        for view in source["views"]:
            if view["id"] in views and profile not in (
                "imod-xf-5.1.12",
                "warp-motion-2.0.0dev41",
            ):
                view["exclusion"] = None
        record.update(
            format="wedge.intake/2",
            native=dict(
                profile=profile,
                views=views,
                source_sha256=source.get("file", {}).get("sha256"),
                files=[original(k) for k in partners],
            ),
        )
    return entry.Request.model_validate_json(encode(record))
