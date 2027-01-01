"""WarpTools 2.0.0dev41 Etomo bindings and standalone IMOD 5.1.12 alignment.

An IMOD stack contains enabled images in their declared series order. Its
one-column rawtlt file cannot carry identifiers, doses or acquisition order.
Keep those in the immutable input ledger, including disabled views. All IMOD
coordinates refer to the actual stack pitch. The Warp XML offsets are in Å.
"""

import hashlib
import math
import re
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal, Self

import mrcfile
import numpy as np
from pydantic import Field, JsonValue, model_validator

from .adapter_io import Step
from .geometry import Pixels, Point, require
from .markerless import center
from .measured import XY, Angle, Name, Pair, Positive, Record, Sha, Size, Transform
from .storage import digest

Axis = Annotated[float, Field(ge=-180, le=180)]
Fraction = Annotated[float, Field(ge=0, le=1)]
Index = Annotated[int, Field(ge=0)]
Nonnegative = Annotated[float, Field(ge=0)]
Stem = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")]


class Options(Record):
    """Scientific options of ts_etomo_patches and ts_etomo_fiducials."""

    method: Literal["patches", "fiducials"]
    angpix: Positive | None = None
    initial_axis: Axis | None = None
    do_axis_search: bool = False
    min_fov: Fraction = 0.0
    mask: bool = False
    patch_size: Positive | None = None  # Å
    fiducial_size: Positive | None = None  # nm
    n_beads_target: Size | None = None

    @model_validator(mode="after")
    def method_fields(self) -> Self:
        if self.method == "patches":
            require(
                self.fiducial_size is None and self.n_beads_target is None,
                "patch tracking does not accept gold diameter or bead count",
            )
        else:
            require(
                self.fiducial_size is not None and self.patch_size is None,
                "fiducial tracking requires diameter in nm and excludes patch size",
            )
        return self


class View(Record):
    id: Name
    source_section: Index
    acquisition: Index
    angle_deg: Angle
    dose_e_A2: Nonnegative
    prior_e_A2: Nonnegative
    plane_sha256: Sha | None
    enabled: bool = True


class Inputs(Record):
    xy: XY
    pitch_A: Positive
    axis_deg: Axis
    views: tuple[View, ...]

    @property
    def selected(self) -> tuple[View, ...]:
        return tuple(v for v in self.views if v.enabled)

    @model_validator(mode="after")
    def coverage(self) -> Self:
        n = len(self.views)
        require(
            len({v.id for v in self.views}) == n
            and len({v.source_section for v in self.views}) == n
            and len({v.acquisition for v in self.views}) == n,
            "ambiguous image identity, section or exposure order",
        )
        prior = 0.0
        for v in sorted(self.views, key=lambda x: x.acquisition):
            require(v.prior_e_A2 + 0.00005 >= prior, "inconsistent cumulative exposure")
            prior = v.prior_e_A2 + v.dose_e_A2
        require(
            len(self.selected) >= 3
            and all(v.plane_sha256 for v in self.selected)
            and len({_angle(v) for v in self.selected}) >= 3,
            "expected at least three distinct tilts and identified selected planes",
        )
        return self


def _angle(v: View) -> str:
    # StackTilts uses single precision, invariant F2, in input order.
    return f"{float(np.float32(v.angle_deg)):.2f}"


def _decimal(x: float) -> str:
    return format(Decimal(str(x)).normalize(), "f")


class Plan(Record):
    inputs: Inputs
    params: Options
    stem: Stem = "S4"
    pass_index: Literal[1, 2] = 1
    fitted_axis_deg: Axis | None = None

    @property
    def tool(self) -> str:
        return "ts_etomo_" + self.params.method

    @property
    def parameters(self) -> dict[str, JsonValue]:
        """Scientific CLI bindings only. The caller owns distributed options."""
        return self.params.model_dump(
            exclude={"method"}, exclude_none=True, exclude_defaults=True
        )

    @property
    def pitch_A(self) -> float:
        return self.params.angpix or self.inputs.pitch_A

    @property
    def xy(self) -> XY:
        scale = self.pitch_A / self.inputs.pitch_A
        x, y = self.inputs.xy
        return round(x / (2 * scale)) * 2, round(y / (2 * scale)) * 2

    @property
    def patches(self) -> bool:
        return self.params.method == "patches"

    @property
    def patch_px(self) -> int:
        return int(
            Decimal(str(self.params.patch_size or 500)) / Decimal(str(self.pitch_A))
        )

    @property
    def axis_deg(self) -> float:
        if self.fitted_axis_deg is not None:
            return self.fitted_axis_deg
        if self.params.initial_axis is not None:
            return self.params.initial_axis
        return self.inputs.axis_deg

    @property
    def search(self) -> bool:
        return self.params.do_axis_search and self.pass_index == 1

    @property
    def track(self) -> bool:
        # The second Warp patch pass repeats tracking. A second fiducial
        # pass asks for setup only and keeps the original model.
        return self.patches or self.pass_index == 1

    @property
    def rawtlt(self) -> str:
        return "".join(_angle(v) + "\n" for v in self.inputs.selected)

    @property
    def directive(self) -> str:
        p = self.params
        values = {
            "setupset.copyarg.userawtlt": "1",
            "setupset.copyarg.stackext": "st",
            "setupset.copyarg.rotation": _decimal(self.axis_deg),
            "setupset.copyarg.pixel": _decimal(self.pitch_A / 10),
        }
        if p.fiducial_size is not None:
            values["setupset.copyarg.gold"] = _decimal(p.fiducial_size)
        values["setupset.copyarg.dual"] = "0"
        if self.patches:
            values["runtime.Fiducials.any.trackingMethod"] = "1"
        values.update(
            {
                "comparam.xcorr.tiltxcorr.FilterRadius2": "0.5",
                "comparam.xcorr.tiltxcorr.ExcludeCentralPeak": "1",
            }
        )
        if self.patches:
            values.update(
                {
                    "comparam.xcorr_pt.tiltxcorr.IterateCorrelations": "4",
                    "comparam.xcorr_pt.imodchopconts.LengthOfPieces": "-1",
                    "comparam.xcorr_pt.tiltxcorr.SizeOfPatchesXandY": f"{self.patch_px},{self.patch_px}",
                    "comparam.xcorr_pt.tiltxcorr.OverlapOfPatchesXandY": "0.8,0.8",
                }
            )
        else:
            values.update(
                {
                    "runtime.Fiducials.any.trackingMethod": "0",
                    "runtime.Fiducials.any.seedingMethod": "1",
                    "comparam.autofidseed.autofidseed.TargetNumberOfBeads": str(
                        p.n_beads_target or 50
                    ),
                }
            )
        values.update(
            {
                "comparam.align.tiltalign.MagOption": "0",
                "comparam.align.tiltalign.TiltOption": "0",
                "comparam.align.tiltalign.RotOption": "-1" if self.search else "0",
                "comparam.restrictalign.restrictalign.UseCrossValidation": "0",
                "comparam.align.tiltalign.RobustFitting": "1",
                "comparam.align.tiltalign.WeightWholeTracks": "1",
            }
        )
        return "".join(f"{key} = {value}\n" for key, value in values.items())

    @property
    def control_name(self) -> str:
        return f"etomo{self.pass_index}.adoc"

    @property
    def steps(self) -> tuple[Step, ...]:
        return self.steps_at(Path("."))

    def steps_at(self, folder: Path) -> tuple[Step, ...]:
        s = self.stem
        return (
            Step(
                (
                    "batchruntomo",
                    "-DirectiveFile",
                    str(folder / self.control_name),
                    "-CurrentLocation",
                    str(folder),
                    "-RootName",
                    s,
                    "-EndingStep",
                    "5" if self.track else "0",
                ),
                ("batchruntomo.log", "align.com", s + ".fid"),
                f"batch{self.pass_index}.stdout",
            ),
            Step(
                ("submfg", "align.com"),
                ("align.log", s + ".xf", s + ".tlt", s + ".xtilt", s + ".resid"),
                f"fit{self.pass_index}.stdout",
            ),
        )

    @model_validator(mode="after")
    def settings(self) -> Self:
        require(
            self.pitch_A >= self.inputs.pitch_A and min(self.xy) >= 2,
            "Etomo cannot upsample or reduce to an empty stack",
        )
        require(
            (self.pass_index == 1 and self.fitted_axis_deg is None)
            or (
                self.pass_index == 2
                and self.params.do_axis_search
                and self.fitted_axis_deg is not None
            ),
            "a second pass needs the searched axis",
        )
        if self.patches:
            require(
                0 < self.patch_px <= min(self.xy),
                "patch outside detector after truncation",
            )
        return self


def plan(
    inputs: Inputs,
    params: Options,
    *,
    stem: str = "S4",
    pass_index: Literal[1, 2] = 1,
    fitted_axis_deg: float | None = None,
) -> Plan:
    return Plan(
        inputs=inputs,
        params=params,
        stem=stem,
        pass_index=pass_index,
        fitted_axis_deg=fitted_axis_deg,
    )


def _header(mrc: mrcfile.mrcfile.MrcFile, xy: XY, pitch: float) -> None:
    h = mrc.header
    require(
        int(h.mode) == 2
        and (int(h.nx), int(h.ny)) == xy
        and tuple(int(v) for v in (h.mapc, h.mapr, h.maps)) == (1, 2, 3)
        and (int(h.nxstart), int(h.nystart), int(h.nzstart)) == (0, 0, 0)
        and max(abs(v) for v in h.origin.tolist()) <= 1e-5
        and abs(float(mrc.voxel_size.x) - pitch) <= 1e-5
        and abs(float(mrc.voxel_size.y) - pitch) <= 1e-5,
        "unexpected MRC grid, pitch or origin",
    )


def _fingerprint(plane: Pixels) -> str:
    require(
        np.isfinite(plane).all() and np.min(plane) < np.max(plane),
        "nonfinite or empty projection",
    )
    return hashlib.sha256(plane).hexdigest()


def _rescale(plane: Pixels, xy: XY) -> Pixels:
    """Warp's unshifted Fourier crop, retaining the positive Nyquist line."""
    w, h = xy
    if plane.shape == (h, w):
        return plane
    fourier = np.fft.rfft2(plane.astype(np.float64)) / plane.size
    rows = np.arange(h)
    rows[rows > h // 2] -= h
    cropped = fourier[rows, : w // 2 + 1]
    return np.asarray(
        np.fft.irfft2(cropped, s=(h, w), axes=(0, 1)) * (w * h), dtype=np.float32
    )


def prepare(
    folder: Path,
    source_mrc: Path,
    plan: Plan,
    *,
    stack_hashes: tuple[str, ...] | None = None,
) -> tuple[str, ...]:
    """Prepare one pass on an unweighted series in a private directory.

    The source contains all rows or exactly the enabled rows in ledger order.
    On a second pass reuse the original staged inputs and tracking outputs.
    """
    require(
        not plan.params.mask, "mask replacement belongs to the Warp stack preparation"
    )
    folder.mkdir(parents=True, exist_ok=True)
    control = folder / plan.control_name
    require(not control.exists(), "existing Etomo directive")
    s = plan.stem
    stack = folder / f"{s}.st"
    tilts = folder / f"{s}.rawtlt"
    hashes: list[str] = []
    if plan.pass_index == 1:
        require(not any(folder.iterdir()), "Etomo first pass needs an empty directory")
        g = plan.inputs
        with mrcfile.mmap(source_mrc, mode="r") as source:
            _header(source, g.xy, g.pitch_A)
            n = int(source.header.nz)
            require(
                n in (len(g.views), len(g.selected)), "wrong number of input images"
            )
            views = g.views if n == len(g.views) else g.selected
            x, y = plan.xy
            with mrcfile.new_mmap(
                stack, shape=(len(g.selected), y, x), mrc_mode=2
            ) as target:
                target.set_image_stack()
                target.voxel_size = plan.pitch_A
                for v, pixels in zip(views, source.data, strict=True):
                    if not v.enabled:
                        continue
                    digest_ = _fingerprint(pixels)
                    require(
                        digest_ == v.plane_sha256,
                        "incorrect source plane or stack order",
                    )
                    plane = _rescale(pixels, plan.xy)
                    target.data[len(hashes)] = plane
                    hashes.append(_fingerprint(plane))
                target.update_header_stats()
        tilts.write_text(plan.rawtlt, encoding="ascii")
    else:
        hashes.extend(_stack(folder, plan, stack_hashes))
        require((folder / f"{s}.fid").is_file(), "second pass missing tracked model")
    with control.open("x", encoding="ascii") as f:
        f.write(plan.directive)
    return tuple(hashes)


def _stack(folder: Path, p: Plan, hashes: tuple[str, ...] | None) -> tuple[str, ...]:
    require(
        (folder / f"{p.stem}.rawtlt").read_text("ascii").splitlines()
        == p.rawtlt.splitlines(),
        "rawtlt contains different signed angles or order",
    )
    with mrcfile.mmap(folder / f"{p.stem}.st", mode="r") as image:
        _header(image, p.xy, p.pitch_A)
        require(
            int(image.header.nz) == len(p.inputs.selected), "stack selection changed"
        )
        observed = tuple(_fingerprint(frame) for frame in image.data)
    if p.params.mask or p.pitch_A != p.inputs.pitch_A:
        require(
            hashes is not None,
            "expected independently verified transformed stack identities",
        )
    else:
        require(
            observed == tuple(v.plane_sha256 for v in p.inputs.selected),
            "stack lost original pixels or view identity",
        )
    require(
        hashes is None or hashes == observed,
        "stack content differs from verified planes",
    )
    return observed


class Row(Record):
    """One raw centered input → aligned matrix and translation in stack pixels."""

    id: Name
    angle_deg: Angle
    transform: Transform

    @property
    def axis_deg(self) -> float:
        a, _, c, _ = self.transform.matrix
        return math.degrees(math.atan2(-c, a))

    def offset_A(self, pitch_A: float) -> Pair:
        a, b, c, d = self.transform.matrix
        tx, ty = self.transform.shift_px
        # Warp uses the transpose, not a recalculated numerical inverse.
        return -(a * tx + c * ty) * pitch_A, -(b * tx + d * ty) * pitch_A


class Model(Record):
    """Rigid tiltalign output, with separate IMOD and native Warp projections."""

    pitch_A: Positive
    rows: tuple[Row, ...]
    origin_px: Point
    centered_shifts_px: tuple[Pair, ...]

    @model_validator(mode="after")
    def validate_origin(self) -> Self:
        c = center(
            tuple(row.angle_deg for row in self.rows),
            tuple(row.transform.shift_px for row in self.rows),
        )
        require(
            len({v.id for v in self.rows}) == len(self.rows)
            and math.dist(self.origin_px, c.native_center_px) <= 1e-9
            and len(self.centered_shifts_px) == len(self.rows)
            and all(
                math.dist(a, b) <= 1e-9
                for a, b in zip(self.centered_shifts_px, c.shifts, strict=True)
            ),
            "ambiguous or inconsistent centered Etomo geometry",
        )
        return self

    def _index(self, id: str) -> int:
        for i, row in enumerate(self.rows):
            if row.id == id:
                return i
        raise ValueError("view not fitted by Etomo")

    def project_A(self, id: str, xyz_A: Point) -> Pair:
        """IMOD projection in centered detector Å after minimum-norm centering."""
        k = self._index(id)
        row = self.rows[k]
        x, y, z = xyz_A
        t = math.radians(row.angle_deg)
        u = x * math.cos(t) + z * math.sin(t)
        dx, dy = self.centered_shifts_px[k]
        a, b, c, d = row.transform.matrix
        det = a * d - b * c
        ux = u - dx * self.pitch_A
        uy = y - dy * self.pitch_A
        return (d * ux - b * uy) / det, (a * uy - c * ux) / det

    def warp_project_A(self, id: str, xyz_A: Point) -> Pair:
        """Native zero-grid Warp model at index-centered XYZ and detector pitch.

        No gauge removal. The delivered Euler tilt acts with the opposite
        depth sign. Both sample-index origins differ by half a pixel from
        Warp's physical half-dimensions.
        """
        row = self.rows[self._index(id)]
        half = self.pitch_A / 2
        x, y, z = (v - half for v in xyz_A)
        t = math.radians(row.angle_deg)
        alpha = math.radians(row.axis_deg)
        u = x * math.cos(t) - z * math.sin(t)
        dx, dy = row.offset_A(self.pitch_A)
        return (
            math.cos(alpha) * u - math.sin(alpha) * y + dx + half,
            math.sin(alpha) * u + math.cos(alpha) * y + dy + half,
        )


class Imported(Record):
    """Normalized values supplied by the caller after reloading the Warp XML."""

    id: Name
    angle_deg: Angle
    axis_deg: Axis
    offset_A: Pair
    prior_e_A2: Nonnegative
    enabled: bool
    fov: Fraction


class ImportCheck(Record):
    angle_error_deg: Nonnegative
    axis_error_deg: Nonnegative
    offset_error_A: Nonnegative
    prior_error_e_A2: Nonnegative
    enabled_ids: tuple[Name, ...]
    fov_omissions: tuple[Name, ...]


class Residuals(Record):
    """Per fitted view. Counts refer to the solution, including zero weights."""

    id: Name
    observations: Size
    mean_px: Nonnegative
    max_px: Nonnegative


class Patches(Record):
    tracks: Size
    selected_tracks: Size
    segments: Size
    selected_segments: Size
    border_xy: tuple[Index, Index]
    overlap: Fraction
    iterations: Size
    piece_length: int
    minimum_overlap: Index

    @model_validator(mode="after")
    def populations(self) -> Self:
        require(
            self.selected_tracks <= self.tracks <= self.segments
            and self.selected_tracks <= self.selected_segments <= self.segments,
            "inconsistent patch and segment populations",
        )
        return self


class Fiducials(Record):
    diameter_px: Positive
    target: Size
    candidates: Size
    accepted: Size
    bottom: Index
    top: Index
    rounds: Size
    local_area_tracking: bool
    missing: Index

    @model_validator(mode="after")
    def populations(self) -> Self:
        require(
            self.bottom + self.top == self.accepted <= self.candidates,
            "inconsistent bead populations",
        )
        return self


class Quality(Record):
    """Observed populations and statistics. No inference from a target count."""

    patches: Patches | None
    fiducials: Fiducials | None
    points_3d: Size
    residuals: tuple[Residuals, ...]
    observations: Size
    mean_nm: Nonnegative
    sd_nm: Nonnegative
    weighted_mean_nm: Nonnegative
    weight_whole_tracks: bool
    weights: Size
    zero_weights: Index
    below_half_weights: Index
    leave_out_searches: Index
    robust_leave_out_nm: Nonnegative | None
    composition_peak_linear: Nonnegative
    composition_peak_px: Nonnegative

    @model_validator(mode="after")
    def populations(self) -> Self:
        require(
            (self.patches is None) != (self.fiducials is None)
            and self.weight_whole_tracks == (self.patches is not None)
            and self.observations == sum(x.observations for x in self.residuals)
            and self.zero_weights <= self.below_half_weights <= self.weights
            and all(x.mean_px <= x.max_px + 1e-8 for x in self.residuals),
            "incomplete fit statistics",
        )
        if self.patches:
            require(
                self.points_3d == self.patches.selected_segments == self.weights,
                "patch weights do not cover the fitted segments",
            )
        else:
            require(
                self.weights == self.observations, "bead weights do not cover the fit"
            )
        return self


class Report(Record):
    plan: Plan
    model: Model
    quality: Quality
    stack_hashes: tuple[Sha, ...]
    tracked_model_sha256: Sha
    directive: str

    @property
    def fitted_axis_deg(self) -> float:
        """Single-series mean axis of fitted rows, before FOV selection."""
        return math.fsum(r.axis_deg for r in self.model.rows) / len(self.model.rows)

    @model_validator(mode="after")
    def coverage(self) -> Self:
        p = self.plan
        selected = p.inputs.selected
        require(
            len(self.stack_hashes) == len(selected) == len(self.model.rows)
            and self.model.pitch_A == p.pitch_A
            and p.patches == (self.quality.patches is not None)
            and tuple(v.id for v in selected)
            == tuple(v.id for v in self.quality.residuals),
            "inconsistent Etomo coverage or sampling",
        )
        if p.pitch_A == p.inputs.pitch_A and not p.params.mask:
            require(
                self.stack_hashes == tuple(v.plane_sha256 for v in selected),
                "unexplained change to active stack pixels",
            )
        for view, row in zip(selected, self.model.rows, strict=True):
            require(
                view.id == row.id
                and abs(row.angle_deg - float(_angle(view))) <= 0.00005,
                "Etomo tilt or identity changed",
            )
            # A fixed axis is constant across XF rows. The actual PIP entry
            # is checked separately. Its requested angle and the effective
            # printed native rotation remain distinct values.
            if not p.search:
                require(
                    abs(math.remainder(row.axis_deg - self.model.rows[0].axis_deg, 360))
                    <= 0.00005,
                    "inconsistent fixed-axis fit",
                )
        _directive(self.directive, p)
        return self


def _pairs(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, sep, val = line.partition("=")
        key = key.strip()
        require(
            sep and key and key not in values and val.strip(), "invalid Etomo entry"
        )
        values[key] = val.strip()
    return values


def _expect(values: dict[str, str], keys: dict[str, str | int | float]) -> None:
    for key, expected in keys.items():
        actual = values.get(key, "")
        if isinstance(expected, str):
            equal = actual == expected
        else:
            equal = bool(actual) and math.isclose(float(actual), expected, abs_tol=1e-7)
        require(equal, f"unexpected Etomo parameter {key}")


def _directive(text: str, p: Plan, *, generated: bool = False) -> None:
    values = _pairs(text)
    expected = _pairs(p.directive)
    if generated:
        require(
            values.pop("setupset.copyarg.name", None) == p.stem
            and values.pop("setupset.datasetDirectory", ""),
            "wrong Etomo data set",
        )
        if p.patches:
            expected["setupset.copyarg.gold"] = "0"
    require(values.keys() == expected.keys(), "Etomo directive entries changed")
    for key, val in expected.items():
        if values[key] == val:
            continue
        try:
            identical = Decimal(values[key]) == Decimal(val)
        except ArithmeticError:
            identical = False
        require(identical, f"Etomo directive differs at {key}")


def _entries(text: str, program: str) -> dict[str, str]:
    begin = f"*** Entries to program {program} ***"
    body = text.partition(begin)[2]
    lines, sep, _ = body.partition("*** End of entries ***")
    require(
        sep and text.count(begin) == 1, f"missing or repeated {program} input block"
    )
    return _pairs(lines)


def _capture(text: str, pattern: str) -> re.Match[str]:
    m = re.search(pattern, text)
    if m is None:
        raise ValueError(f"missing Etomo diagnostic matching {pattern}")
    return m


def _log(folder: Path, command: str) -> str:
    text = (folder / f"{command}.log").read_text(errors="replace")
    tail = (
        "SUCCESSFULLY COMPLETED"
        if command == "align"
        else "SUCCESSFULLY COMPLETED\nCHUNK DONE"
    )
    require(
        text.rstrip().endswith(tail) and "\nERROR:" not in text,
        f"incomplete IMOD command {command}",
    )
    return text


def _batch(folder: Path, p: Plan) -> None:
    batch = (folder / "batchruntomo.log").read_text(errors="replace")
    latest = batch.rpartition("Batchruntomo started on data set ")[2]
    require(
        latest.startswith(p.stem + ",")
        and "Reached step 0" in latest
        and "ABORT" not in latest
        and "ERROR:" not in latest,
        "batchruntomo did not complete setup",
    )
    if p.track:
        commands = (
            ("xcorr", "prenewst", "xcorr_pt")
            if p.patches
            else ("xcorr", "prenewst", "autofidseed", "track")
        )
        require(
            f"Completed dataset {p.stem} through step 5 " in latest
            and all(f"Successfully finished {k}.com " in latest for k in commands),
            "batchruntomo did not complete tracking",
        )
    else:
        require(latest.rstrip().endswith("Reached step 0"), "unexpected tracking pass")
    _directive((folder / "batchDirective.adoc").read_text(), p, generated=True)


def _coarse(folder: Path, p: Plan) -> float:
    s = p.stem
    params = p.params
    axis = (
        p.axis_deg
        if p.track
        else (
            params.initial_axis
            if params.initial_axis is not None
            else p.inputs.axis_deg
        )
    )
    _expect(
        _entries(_log(folder, "xcorr"), "tiltxcorr"),
        {
            "InputFile": s + ".st",
            "OutputFile": s + ".prexf",
            "TiltFile": s + ".rawtlt",
            "RotationAngle": axis,
            "PixelSize": p.pitch_A / 10,
            "FilterRadius2": 0.5,
            "FilterSigma1": 0.03,
            "FilterSigma2": 0.05,
            "ExcludeCentralPeak": 1,
        },
    )
    _expect(
        _entries(_log(folder, "prenewst"), "newstack"),
        {
            "InputFile": s + ".st",
            "OutputFile": s + "_preali.mrc",
            "TransformFile": s + ".prexg",
            "BinByFactor": 1,
            "ImagesAreBinned": 1,
            "ModeToOutput": 0,
            "FloatDensities": 2,
        },
    )
    return axis


def _patches(folder: Path, p: Plan, align: str) -> Patches:
    text = _log(folder, "xcorr_pt")
    s = p.stem
    corr = _entries(text, "tiltxcorr")
    _expect(
        corr,
        {
            "InputFile": s + "_preali.mrc",
            "OutputFile": s + "_pt.fid",
            "RotationAngle": p.axis_deg,
            "TiltFile": s + ".rawtlt",
            "PrealignmentTransformFile": s + ".prexg",
            "ImagesAreBinned": 1,
            "PixelSize": p.pitch_A / 10,
            "FilterRadius2": 0.5,
            "FilterSigma1": 0.03,
            "FilterSigma2": 0.05,
            "ExcludeCentralPeak": 1,
            "SizeOfPatchesXandY": f"{p.patch_px},{p.patch_px}",
            "OverlapOfPatchesXandY": "0.8,0.8",
            "IterateCorrelations": 4,
        },
    )
    bx, by = (int(x) for x in corr["BordersInXandY"].split(","))
    chop = _entries(text, "imodchopconts")
    _expect(
        chop,
        {
            "InputModel": s + "_pt.fid",
            "OutputModel": s + ".fid",
            "LengthOfPieces": -1,
            "AssignSurfaces": 1,
        },
    )
    counts = _capture(
        text, r"Number of contours in selected objects changed from (\d+) to (\d+)"
    )
    tracks, segments = map(int, counts.groups())
    # 5.1.12 can subsample whole tracks. Use the actual populations, without
    # assuming a numeric cutoff or a fixed count of observations per segment.
    selection = re.search(
        r"Selected (\d+) of (\d+) full tracks, (\d+) of (\d+) track segments", align
    )
    selected_tracks, selected_segments = tracks, segments
    if selection:
        selected_tracks, n, selected_segments, m = map(int, selection.groups())
        require((n, m) == (tracks, segments), "tiltalign read a different patch model")
    return Patches(
        tracks=tracks,
        selected_tracks=selected_tracks,
        segments=segments,
        selected_segments=selected_segments,
        border_xy=(bx, by),
        overlap=0.8,
        iterations=4,
        piece_length=-1,
        minimum_overlap=int(chop["MinimumOverlap"]),
    )


def _fiducials(folder: Path, p: Plan, axis: float) -> Fiducials:
    s = p.stem
    seed = _log(folder, "autofidseed")
    target = p.params.n_beads_target or 50
    _expect(
        _entries(seed, "autofidseed"),
        {
            "TrackCommandFile": "track.com",
            "TargetNumberOfBeads": target,
            "TwoSurfaces": 1,
        },
    )
    candidates = int(_capture(seed, r"(\d+) candidate points")[1])
    accepted, bottom, top = map(
        int,
        _capture(
            seed,
            r"Final:\s+total points accepted = (\d+)\s+-\s+on bottom = (\d+)\s*, on top = (\d+)",
        ).groups(),
    )
    track = _log(folder, "track")
    bead = _entries(track, "beadtrack")
    _expect(
        bead,
        {
            "ImageFile": s + "_preali.mrc",
            "InputSeedModel": s + ".seed",
            "OutputModel": s + ".fid",
            "PrealignTransformFile": s + ".prexg",
            "ImagesAreBinned": 1,
            "PixelSize": p.pitch_A / 10,
            "RotationAngle": axis,
            "TiltFile": s + ".rawtlt",
        },
    )
    diameter = float(bead["BeadDiameter"])
    require(
        abs(diameter - (p.params.fiducial_size or 0) * 10 / p.pitch_A) <= 0.00501,
        "bead diameter differs from nanometre input",
    )
    rounds = int(bead["RoundsOfTracking"])
    require(
        re.search(rf"For area\s+\d+, round\s+{rounds}:", track),
        "incomplete tracking rounds",
    )
    return Fiducials(
        diameter_px=diameter,
        target=target,
        candidates=candidates,
        accepted=accepted,
        bottom=bottom,
        top=top,
        rounds=rounds,
        local_area_tracking=bead["LocalAreaTracking"] == "1",
        missing=int(_capture(track, r"Total points missing =\s*(\d+)")[1]),
    )


def _fit(folder: Path, p: Plan) -> str:
    s = p.stem
    text = _log(folder, "align")
    opts = _entries(text, "tiltalign")
    _expect(
        opts,
        {
            "ModelFile": s + ".fid",
            "ImageFile": s + "_preali.mrc",
            "TiltFile": s + ".rawtlt",
            "OutputResidualFile": s + ".resid",
            "OutputTransformFile": s + ".tltxf",
            "OutputTiltFile": s + ".tlt",
            "OutputXAxisTiltFile": s + ".xtilt",
            "UnbinnedPixelSize": p.pitch_A / 10,
            "ImagesAreBinned": 1,
            "RotOption": -1 if p.search else 0,
            "RotationAngle": p.axis_deg,
            "AngleOffset": 0,
            "TiltOption": 0,
            "BeamTiltOption": 0,
            "MagOption": 0,
            "XStretchOption": 0,
            "SkewOption": 0,
            "XTiltOption": 0,
            "AxisZShift": 0,
            "LocalAlignments": 0,
            "RobustFitting": 1,
            "WeightWholeTracks": 1,
            "CrossValidate": 1,
        },
    )
    require(
        not {"ExcludeList", "IncludeList", "IncludeStartEndInc"}.intersection(opts),
        "unexpected additional IMOD selection",
    )
    _expect(
        _entries(text, "xfproduct"),
        {
            "InputFile1": s + ".prexg",
            "InputFile2": s + ".tltxf",
            "OutputFile": s + "_fid.xf",
        },
    )
    return text


def _table(file: Path, n: int, width: int) -> list[list[float]]:
    rows = [
        [float(x) for x in line.split()]
        for line in file.read_text("ascii").splitlines()
    ]
    require(
        len(rows) == n
        and all(len(row) == width and all(map(math.isfinite, row)) for row in rows),
        f"invalid dimensions or values in {file.name}",
    )
    return rows


def _geometry(folder: Path, p: Plan) -> tuple[Model, float, float]:
    s = p.stem
    selected = p.inputs.selected
    n = len(selected)
    angles = tuple(r[0] for r in _table(folder / (s + ".tlt"), n, 1))
    require(
        all(r[0] == 0 for r in _table(folder / (s + ".xtilt"), n, 1)),
        "nonzero X tilt cannot be represented",
    )
    for ext in ("xf", "tlt"):
        require(
            digest(folder / f"{s}.{ext}") == digest(folder / f"{s}_fid.{ext}"),
            f"final {ext} differs from the fit",
        )
    rows = []
    coarse = _table(folder / (s + ".prexg"), n, 6)
    fit = _table(folder / (s + ".tltxf"), n, 6)
    final = _table(folder / (s + ".xf"), n, 6)
    matrix_err = shift_err = 0.0
    for v, angle, c, f, total in zip(selected, angles, coarse, fit, final, strict=True):
        a, b, d, e, dx, dy = f
        q, r, u, w, tx, ty = c
        composed = (a * q + b * u, a * r + b * w, d * q + e * u, d * r + e * w)
        matrix_err = max(
            matrix_err, *(abs(x - y) for x, y in zip(composed, total[:4], strict=True))
        )
        shift_err = max(
            shift_err,
            abs(a * tx + b * ty + dx - total[4]),
            abs(d * tx + e * ty + dy - total[5]),
        )
        xf = Transform(
            matrix=(total[0], total[1], total[2], total[3]),
            shift_px=(total[4], total[5]),
        )
        rows.append(Row(id=v.id, angle_deg=angle, transform=xf))
    # XFPRODUCT works from the two printed operands and prints the product
    # to seven decimal places for coefficients and three for displacements.
    require(
        matrix_err <= 2e-6 and shift_err <= 0.001,
        "combined transforms disagree with coarse alignment and tiltalign",
    )
    origin = center(angles, tuple(row.transform.shift_px for row in rows))
    model = Model(
        pitch_A=p.pitch_A,
        rows=tuple(rows),
        origin_px=origin.native_center_px,
        centered_shifts_px=origin.shifts,
    )
    return model, matrix_err, shift_err


def _residuals(
    file: Path, p: Plan, count: int, reported_nm: float
) -> tuple[Residuals, ...]:
    views = p.inputs.selected
    totals = [0.0] * len(views)
    peaks = [0.0] * len(views)
    counts = [0] * len(views)
    with file.open(encoding="ascii") as stream:
        require(
            stream.readline().split() == [str(count), "residuals"],
            "residual count differs from tiltalign",
        )
        for line in stream:
            x, y, j, dx, dy = map(float, line.split())
            require(
                all(map(math.isfinite, (x, y, dx, dy)))
                and j.is_integer()
                and 0 <= j < len(views),
                "invalid residual or section",
            )
            i = int(j)
            size = math.hypot(dx, dy)
            counts[i] += 1
            totals[i] += size
            peaks[i] = max(peaks[i], size)
    require(
        sum(counts) == count and min(counts) > 0,
        "missing residuals or unobserved views",
    )
    # The residual components are printed to 0.01 px, the mean to 0.0001 nm.
    pitch_nm = p.pitch_A / 10
    require(
        abs(sum(totals) * pitch_nm / count - reported_nm)
        <= math.sqrt(2) * 0.005 * pitch_nm + 0.00005 + 1e-9,
        "residual lengths disagree with tiltalign or sampling",
    )
    return tuple(
        Residuals(
            id=view.id,
            observations=counts[i],
            mean_px=totals[i] / counts[i],
            max_px=peaks[i],
        )
        for i, view in enumerate(views)
    )


def _quality(
    folder: Path, p: Plan, text: str, axis: float, linear: float, shift: float
) -> Quality:
    n, variables, points, count = map(
        int,
        _capture(
            text,
            r"(\d+) views,\s+(\d+) geometric variables,\s+(\d+) 3-D points,\s+(\d+) projection points",
        ).groups(),
    )
    require(
        n == len(p.inputs.selected) and variables == int(p.search),
        "different view count or free geometry",
    )
    mean, sd = map(
        float,
        _capture(text, r"Residual error mean and sd:\s+(\S+)\s+(\S+) nm").groups(),
    )
    weighted = float(_capture(text, r"Residual error weighted mean:\s+(\S+)\s+nm")[1])
    weights, zero, below = map(
        int,
        _capture(
            text, r"(\d+) weights:\s+(\d+) are 0,[^\n]*?(\d+) \([^)\n]*\) are < \.5"
        ).groups(),
    )
    searches = re.search(r"Running (\d+) searches with points left out", text)
    leaveout = re.search(
        r"Global\s+robust leave-out error \(\s*\d+ pts\):\s+(\S+) nm", text
    )
    return Quality(
        patches=_patches(folder, p, text) if p.patches else None,
        fiducials=None if p.patches else _fiducials(folder, p, axis),
        points_3d=points,
        observations=count,
        residuals=_residuals(folder / (p.stem + ".resid"), p, count, mean),
        mean_nm=mean,
        sd_nm=sd,
        weighted_mean_nm=weighted,
        weight_whole_tracks="ignored for non-patch track model" not in text,
        weights=weights,
        zero_weights=zero,
        below_half_weights=below,
        leave_out_searches=int(searches[1]) if searches else 0,
        robust_leave_out_nm=float(leaveout[1]) if leaveout else None,
        composition_peak_linear=linear,
        composition_peak_px=shift,
    )


def read(
    folder: Path,
    plan: Plan,
    *,
    directive: str | None = None,
    stack_hashes: tuple[str, ...] | None = None,
) -> Report:
    """Inspect one completed pass in its original working directory.

    Capture the first report before starting another fit in the same stage.
    The caller validates child exits and, for Warp jobs, the reloaded XML.
    """
    s = plan.stem
    if directive is None:
        directive = (folder / plan.control_name).read_text(encoding="ascii")
    _directive(directive, plan)
    _batch(folder, plan)
    require(
        not (folder / f"{s}local.xf").exists()
        and not (folder / f"{s}_cutviews0.rawtlt").exists(),
        "unrepresented local correction or extra cut views",
    )
    verified = _stack(folder, plan, stack_hashes)
    fid = folder / f"{s}.fid"
    require(fid.stat().st_size > 0, "missing tracked model")
    axis = _coarse(folder, plan)
    text = _fit(folder, plan)
    model, linear, shift = _geometry(folder, plan)
    quality = _quality(folder, plan, text, axis, linear, shift)
    return Report(
        plan=plan,
        model=model,
        quality=quality,
        tracked_model_sha256=digest(fid),
        stack_hashes=verified,
        directive=directive,
    )


def compare_import(report: Report, values: tuple[Imported, ...]) -> ImportCheck:
    """Check saved native values, measured FOV threshold and original order.

    The caller normalizes file names to immutable view ids and independently
    verifies the geometric field-of-view calculation against the actual grid.
    """
    p = report.plan
    require(
        tuple(v.id for v in p.inputs.views) == tuple(v.id for v in values),
        "different Warp view identities or order",
    )
    fitted = {row.id: row for row in report.model.rows}
    enabled: list[str] = []
    dropped: list[str] = []
    tilt = axis = prior = offset = 0.0
    for v, x in zip(p.inputs.views, values, strict=True):
        prior = max(prior, abs(x.prior_e_A2 - v.prior_e_A2))
        if not v.enabled:
            require(not x.enabled and x.fov == 0.0, "omitted Warp projection restored")
            tilt = max(tilt, abs(x.angle_deg - v.angle_deg))
            continue
        row = fitted[x.id]
        tilt = max(tilt, abs(x.angle_deg - row.angle_deg))
        axis = max(axis, abs(math.remainder(x.axis_deg - row.axis_deg, 360)))
        offset = max(
            offset,
            *(
                abs(i - j)
                for i, j in zip(x.offset_A, row.offset_A(p.pitch_A), strict=True)
            ),
        )
        require(
            x.enabled == bool(np.float32(x.fov) >= np.float32(p.params.min_fov)),
            "Warp FOV exclusion differs from the configured threshold",
        )
        (enabled if x.enabled else dropped).append(x.id)
    require(
        tilt <= 5e-5 and axis <= 5e-5 and offset <= 5e-4 and prior <= 5e-5,
        "Warp angle, axis, offset or pre-exposure disagrees with IMOD inputs and output",
    )
    return ImportCheck(
        angle_error_deg=tilt,
        axis_error_deg=axis,
        offset_error_A=offset,
        prior_error_e_A2=prior,
        enabled_ids=tuple(enabled),
        fov_omissions=tuple(dropped),
    )
