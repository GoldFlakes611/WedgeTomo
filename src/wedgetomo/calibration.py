"""Cross-check the P1 controls after transfer without the project or its executables."""

import hashlib
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np

from . import bundle, geometry, readers
from .fields import Block
from .geometry import require

if TYPE_CHECKING:
    from .science import Member, Metric


def check(member: "Member") -> None:
    """A calibration result reports measured landmarks separately from the target."""
    fit = member.fit
    require(
        len(member.p1_reference_A) == 12
        and fit
        and fit.model == "translation"
        and fit.method == "global fiducial translation"
        and fit.producer == "tiltalign"
        and (fit.tracks, fit.transforms, fit.diagnostics)
        == ("tracks.fid", "canonical.xf", "fit.resid")
        and member.stack == "raw.mrc"
        and member.aligned == "aligned.mrc"
        and member.stage in ("fitted", "volume")
        and member.acquisition is None
        and member.window is None
        and member.gain is None
        and member.optics.defocus_hand == "negative"
        and all(
            a.branch in ("unknown", "unweighted")
            for a in member.assets
            if a.kind in ("stack", "aligned", "volume")
        )
        and tuple(
            (t.operation, t.state, t.model, t.branch)
            for t in member.history
            if t.branch != "volume"
        )
        == (
            ("motion", "applied", "P1 preparation", "all"),
            ("alignment", "estimated", "fiducial translation", "all"),
            ("alignment", "applied", "IMOD newstack", "unweighted"),
        )
        and member.applied("unweighted") == ("motion", "alignment")
        and member.included
        == tuple(k for k in member.aligned_ids if k in set(member.included))
        and fit.axis_deg == member.axis_deg == 0
        and member.frame
        and member.frame.xy == (160, 160)
        and member.frame.angpix == 10
        and member.stack
        and member.stack_ids == tuple(v.id for v in member.views)
        and member.aligned
        and len(member.aligned_ids) == 31
        and len(member.views) == 32
        and len(member.tracks) == 1
        and member.tracks[0].kind == "bead"
        and member.tracks[0].view_ids == member.stack_ids
        and len(member.tracks[0].track_ids) == 8
        and all(
            v.nominal_deg == v.effective_deg
            and v.id == v.exposure
            and v.frames is None
            and v.focus is None
            and v.motion is None
            and v.projection_A
            and ((v.transform is not None) == (v.id in member.aligned_ids))
            and (not v.transform or v.transform.target.xy == (160, 160))
            for v in member.views
        ),
        "incomplete P1 translation controls",
    )
    metrics = {m.name: m for m in member.metrics}
    require(len(metrics) == len(member.metrics), "ambiguous P1 metric")

    def metric(name: str, unit: str, count: int) -> "Metric":
        m = metrics.get(name)
        if m is None or m.unit != unit or m.count != count:
            raise ValueError(f"inconsistent P1 metric {name}")
        return m

    residual = metric("mean residual", "nm", 31 * 8)
    require(
        not residual.worst
        and residual.method == "tiltalign"
        and residual.population == "included fiducial observations"
        and residual.limit in (None, 0.15)
        and residual.value <= 0.15,
        "inconsistent P1 residual, limit or observation population",
    )
    for name, unit, count, limit in (
        ("max_translation_error_px", "px", 31, 0.2),
        ("max_spot_error_px", "px", 31 * 12, 0.8),
        ("max_density_error", "density", 31 * 160 * 160, 0.004),
    ):
        m = metric(name, unit, count)
        require(
            m.limit == limit
            and m.value <= limit
            and m.worst
            and m.worst[0] in member.aligned_ids
            and (
                len(m.worst) == 2 and type(m.worst[1]) is int and 0 <= m.worst[1] < 12
                if name == "max_spot_error_px"
                else len(m.worst) == 1
            ),
            "inconsistent P1 alignment check",
        )
    v = member.volume
    if not v:
        require(
            not any(m.population == "P1 dark landmarks" for m in member.metrics),
            "missing P1 reconstruction",
        )
        return
    if not v.landmarks_A and not any(
        m.population == "P1 dark landmarks" for m in member.metrics
    ):
        # Another reconstruction may use the same P1 alignment.
        return
    from .science import DC, RAMP

    imod = v.producer == "tilt"
    if imod:
        control = member.resources().get("tilt.in")
        known = (
            control
            and control.sha256 == hashlib.sha256(readers.TILT.encode()).hexdigest()
        )
        require(
            v.filter == (RAMP if known else None)
            and v.algorithm == "radial weighted backprojection"
            and v.weighting == "interval-weighted backprojection",
            "inconsistent P1 IMOD filter or weighting",
        )
    else:
        require(
            v.filter == DC
            and v.algorithm == "unweighted real-space, per-image DC removed"
            and v.weighting == "unweighted",
            "inconsistent P1 RELION filter or weighting",
        )
    require(
        member.applied("volume") == (("motion", "filter") if v.filter else ("motion",)),
        "unexpected P1 volume correction",
    )
    require(
        (imod or v.producer == "relion_tomo_reconstruct_tomogram")
        and v.shape_xyz == (160, 160, 64)
        and v.voxel_A == (10.0, 10.0, 10.0)
        and v.axes_crs == ((1, -3, 2) if imod else (1, 2, 3))
        and v.origin_A == (-795.0, -795.0, 315.0 if imod else -315.0)
        and v.included == member.aligned_ids,
        "inconsistent P1 reconstruction grid or projections",
    )
    expected = geometry.errors(member.p1_reference_A, v.landmarks_A)
    axes = zip("xyz", expected["max_axes_A"], expected["worst_axes"], strict=True)
    for name, value, index in [
        ("max_distance_A", expected["max_distance_A"], expected["worst"]),
        *((f"max_{axis}_A", val, i) for axis, val, i in axes),
    ]:
        m = metric(name, "Å", 12)
        require(
            m.population == "P1 dark landmarks"
            and math.isclose(m.value, value, rel_tol=1e-12, abs_tol=1e-10)
            and m.worst == (index,),
            "P1 landmark metric disagrees with coordinates",
        )
    require(
        metric("min_contrast", "standard deviations", 12).value >= 3,
        "weak P1 landmark contrast",
    )
    if "max_abs_error" in metrics:
        signal = metric("max_abs_error", "density", math.prod(v.shape_xyz))
        require(
            signal.limit == (0.004 if imod else 2e-5)
            and signal.value <= signal.limit
            and len(signal.worst) == 3
            and all(
                type(i) is int and 0 <= i < n
                for i, n in zip(signal.worst, reversed(v.shape_xyz), strict=True)
            ),
            "inconsistent P1 voxel check",
        )


def check_tracks(member: "Member", blocks: Mapping[str, Block]) -> bundle.Bundle:
    """Reconstruct the original calibration ledger from the transferred values."""
    rows = blocks[member.tracks[0].block].decode()
    require(rows.shape == (256, 4), "incomplete P1 tracks")
    tracks = np.empty((32, 8, 2))
    for i, j, x, y in rows:
        tracks[int(j), int(i)] = (x, y)
    series = bundle.Bundle.model_validate(
        {
            "schema_version": 1,
            "series": member.series,
            "pixel_A": 10.0,
            "axis_deg": member.axis_deg,
            "frame": "right-handed-y-up",
            "history": ("motion_corrected",),
            "optics": {
                "voltage_kV": member.optics.voltage_kV,
                "cs_mm": member.optics.cs_mm,
                "amplitude_contrast": member.optics.amplitude_contrast,
                "hand": -1 if member.optics.defocus_hand == "negative" else 1,
            },
            "landmarks_A": member.p1_reference_A,
            "views": tuple(
                {
                    "id": v.id,
                    "section": v.section,
                    "acquisition": v.acquisition,
                    "angle_deg": v.nominal_deg,
                    "pre_exposure_e_A2": v.prior_e_A2,
                    "defocus_A": v.reported_defocus_A,
                    "sha256": v.plane_sha256,
                    "tracks_px": tuple(
                        tuple(pair) for pair in tracks[v.section].tolist()
                    ),
                    "exclusion": None if v.id in member.aligned_ids else v.exclusion,
                }
                for v in member.views
            ),
            "selection": member.aligned_ids,
        }
    )
    fitted = {v.id: v.transform.rigid.shift_px for v in member.views if v.transform}
    errors = {}
    for view in series.views:
        # The excluded repeat was also acquired and measured. Only the fit
        # statistic, not the integer-shift control, omits its eight beads.
        ideal = series.expected_shift(view)
        if view.exclusion is not None:
            continue
        errors[view.id] = max(
            abs(x - y) for x, y in zip(ideal, fitted[view.id], strict=True)
        )
    metric = next(m for m in member.metrics if m.name == "max_translation_error_px")
    # The original tiltalign error precedes rounding the shifts to 7 places.
    require(
        abs(max(errors.values()) - metric.value) <= 5.01e-8
        and abs(errors[str(metric.worst[0])] - metric.value) <= 5.01e-8,
        "P1 translation error and bead coordinates disagree",
    )
    return series
