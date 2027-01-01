"""RELION 5.1.1 SerialEM import of a single, complete acquisition ledger.

The native importer joins basenames, orders by local exposure time and emits
metadata only. The ZValue index, original identity and project selection remain
explicit even when the chronological STAR order differs.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Annotated, Literal, Self

from pydantic import Field, JsonValue, model_validator

from . import bundle, mdoc, relion_options, relion_star, science, snapshot, storage
from .backend_settings import Settings
from .fields import MAX_BLOCK
from .geometry import require
from .measured import XY, Angle, Asset, Name, Pair, Positive, Record, Size

KEY = "relion.serialem"
ROLE = "native-relion-serialem-5.1.1-e7823d2-0000"
MTF_ROLE = "native-relion-serialem-5.1.1-e7823d2-0001"
_GROUP = r"^[A-Za-z0-9][A-Za-z0-9_+-]*$"
Token = Annotated[str, Field(max_length=100, pattern=_GROUP)]


class Options(Record):
    optics_group_name: Token = "WC"
    prefix: Token | None = None
    images_are_motion_corrected: bool = False
    use_mtf: bool | None = None
    invert_defocus_handedness: bool | None = None
    dose_per_tilt_image: Positive | None = None
    dose_per_movie_frame: Positive | None = None

    @model_validator(mode="after")
    def exclusive(self) -> Self:
        require(
            self.dose_per_tilt_image is None or self.dose_per_movie_frame is None,
            "choose either exposure or movie-frame dose",
        )
        require(
            not self.images_are_motion_corrected or self.dose_per_movie_frame is None,
            "use exposure dose for the corrected-image branch",
        )
        return self


class View(Record):
    id: Name
    section: science.Index0
    acquisition: Size
    local_time: Name
    exclusion: bundle.Text | None
    image: Asset
    movie_frames: Size
    stage_xy_um: Pair
    tilt_deg: Angle
    prior_e_A2: science.Nonnegative
    dose_e_A2: Positive
    target_defocus_um: float | None


class Sample(Record):
    frequency_inv_pixel: float = Field(ge=0, le=0.5)
    value: float = Field(ge=1e-10, le=1.0)


class Mtf(Record):
    """A detector MTF reference in the original sampling. Import applies no filter."""

    file: Asset
    pitch_A: Positive
    points: tuple[Sample, ...] = Field(min_length=2)
    applied: Literal[False] = False

    @property
    def frequencies_inv_A(self) -> tuple[float, ...]:
        return tuple(p.frequency_inv_pixel / self.pitch_A for p in self.points)

    @model_validator(mode="after")
    def calibration(self) -> Self:
        xs = [p.frequency_inv_pixel for p in self.points]
        n = len(xs)
        require(
            self.file.path == "mtf.star"
            and xs[0] == 0
            and xs[-1] == 0.5
            and all(b > a for a, b in zip(xs, xs[1:], strict=False))
            and all(abs(x - 0.5 * i / (n - 1)) <= 5.001e-7 for i, x in enumerate(xs)),
            "detector MTF needs uniform increasing 0 to 0.5 inverse pixel sampling",
        )
        return self


def _mtf(m: science.Member, raw: bytes | None, pitch: float) -> Mtf | None:
    file = m.resources().get(MTF_ROLE)
    if file is None:
        require(raw is None, "MTF curve has no assigned detector asset")
        return None
    if (
        raw is None
        or len(raw) > MAX_BLOCK
        or hashlib.sha256(raw).hexdigest() != file.sha256
    ):
        raise ValueError("missing, oversized or changed MTF curve")
    tables = relion_star.parse(raw)
    require(
        list(tables) == [""]
        and all(r.keys() == {"MtfValue", "ResolutionInversePixel"} for r in tables[""]),
        "expected MTF STAR data_ table with resolution and MTF labels",
    )
    return Mtf(
        file=Asset(path="mtf.star", sha256=file.sha256),
        pitch_A=pitch,
        points=tuple(
            Sample(
                frequency_inv_pixel=float(r["ResolutionInversePixel"]),
                value=float(r["MtfValue"]),
            )
            for r in tables[""]
        ),
    )


class Ledger(Record):
    mdoc: Asset
    mtf: Mtf | None = None
    views: tuple[View, ...] = Field(min_length=2)
    xy: XY
    pitch_A: Positive
    axis_deg: science.Rotation
    voltage_kV: Positive
    cs_mm: science.Nonnegative
    amplitude_contrast: science.Fraction
    branch: Literal["movies", "full"]
    specimen_hand: science.Hand

    @model_validator(mode="after")
    def chronology(self) -> Self:
        require(
            self.mtf is None or self.mtf.pitch_A == self.pitch_A,
            "detector MTF calibration differs from the original data",
        )
        n = len(self.views)
        require(
            len({v.id for v in self.views}) == n
            and sorted(v.section for v in self.views) == list(range(n))
            and len({v.image.path for v in self.views}) == n
            and len({Path(v.image.path).name.split(".")[0] for v in self.views}) == n,
            "duplicate view, section or RELION image basename",
        )
        last = ""
        for i, v in enumerate(self.views, 1):
            require(
                v.acquisition == i and last < v.local_time,
                "ambiguous acquisition chronology",
            )
            last = v.local_time
            require(
                v.image.path.startswith(self.branch + "/"), "mixed SerialEM image roles"
            )
        require(
            len({v.target_defocus_um is None for v in self.views}) == 1,
            "incomplete target defocus",
        )
        return self


def _number(a: float, b: float, label: str) -> None:
    require(
        math.isfinite(a) and math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-7),
        f"SerialEM and project disagree on {label}",
    )


def _meta(m: science.Member) -> science.Resource:
    resource = m.resources().get(ROLE)
    if resource is None:
        raise ValueError("SerialEM import requires a linked MDOC")
    return resource


def _ledger(m: science.Member, raw: bytes, mtf: bytes | None = None) -> Ledger:
    md = _meta(m)
    require(
        len(raw) <= MAX_BLOCK and hashlib.sha256(raw).hexdigest() == md.sha256,
        "changed or oversized MDOC",
    )
    require(m.stage in ("movies", "views"), "supply linked movies or corrected images")
    if m.frame is None or m.axis_deg is None:
        raise ValueError("missing detector or axis")
    vlt, cs, q = m.optics.voltage_kV, m.optics.cs_mm, m.optics.amplitude_contrast
    if vlt is None or cs is None or q is None:
        raise ValueError("SerialEM import requires voltage, Cs and amplitude contrast")
    header, _, rows = mdoc.parse_blocks(raw.decode("utf-8-sig"), detector=True)
    filename = Path((md.origin or md).path).name
    require(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_+-]*[.]mdoc", filename),
        "expected a single unambiguous NAME.mdoc",
    )
    if "ImageFile" in header:
        require(
            PureWindowsPath(header["ImageFile"]).stem == Path(filename).stem,
            "MDOC and image series differ",
        )
    require(
        len(rows) == len(m.views)
        and tuple(int(v) for v in mdoc._required(header, "ImageSize").split())
        == m.frame.xy,
        "MDOC detector or section count mismatch",
    )
    _number(float(mdoc._required(header, "PixelSpacing")), m.frame.angpix, "pixel size")
    if "Voltage" in header:
        _number(float(header["Voltage"]), vlt, "voltage")
    data = m.resources()
    records = []
    branch: Literal["movies", "full"] = "movies" if m.stage == "movies" else "full"
    for v in m.views:
        require(v.section < len(rows), "MDOC section out of range")
        row = rows[v.section]
        pos = tuple(map(float, mdoc._required(row, "StagePosition").split()))
        require(len(pos) == 2, "expected a SerialEM stage position")
        stamp = mdoc._date(mdoc._required(row, "DateTime"))
        require(
            v.acquired_local in (None, stamp),
            "MDOC acquisition time disagrees with project",
        )
        if v.acquisition is None or v.dose_e_A2 is None or v.prior_e_A2 is None:
            raise ValueError("SerialEM needs exposure order, dose and pre-exposure")
        label = PureWindowsPath(mdoc._required(row, "SubFramePath")).name
        require(
            label == v.source_label
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*[.]mrc", label),
            "MDOC section does not name the assigned MRC image",
        )
        _number(float(mdoc._required(row, "TiltAngle")), v.nominal_deg, "signed tilt")
        for name, expected in (
            ("RotationAngle", m.axis_deg),
            ("PixelSpacing", m.frame.angpix),
            ("ExposureDose", v.dose_e_A2),
            ("PriorRecordDose", v.prior_e_A2),
        ):
            if name in row:
                _number(float(row[name]), expected, name)
        count = int(mdoc._required(row, "NumSubFrames"))
        if "FrameDosesAndNumber" in row:
            mdoc._dose(row, count)
        if branch == "movies":
            if not v.frames or v.frames.count != count:
                raise ValueError("MDOC movie frame count mismatch")
            role = v.frames.movie
        else:
            if not v.image or v.frames:
                raise ValueError("expected corrected images only")
            role = v.image
        resource = data[role]
        require(
            resource.kind == ("movie" if branch == "movies" else "view"),
            "SerialEM input role mismatch",
        )
        records.append(
            View(
                id=v.id,
                section=v.section,
                acquisition=v.acquisition,
                local_time=stamp,
                exclusion=v.exclusion,
                image=Asset(path=f"{branch}/{label}", sha256=resource.sha256),
                stage_xy_um=(pos[0], pos[1]),
                movie_frames=count,
                tilt_deg=v.nominal_deg,
                prior_e_A2=v.prior_e_A2,
                dose_e_A2=v.dose_e_A2,
                target_defocus_um=float(row["TargetDefocus"])
                if "TargetDefocus" in row
                else None,
            )
        )
    return Ledger(
        mdoc=Asset(path=filename, sha256=md.sha256),
        mtf=_mtf(m, mtf, m.frame.angpix),
        views=tuple(sorted(records, key=lambda x: x.acquisition)),
        xy=m.frame.xy,
        pitch_A=m.frame.angpix,
        axis_deg=m.axis_deg,
        voltage_kV=vlt,
        cs_mm=cs,
        amplitude_contrast=q,
        branch=branch,
        specimen_hand=m.optics.specimen_hand,
    )


def validate(m: science.Member, mdoc: bytes, mtf: bytes | None = None) -> None:
    """Compare every linked ZValue section to the declared exposure at intake."""
    ledger = _ledger(m, mdoc, mtf)
    # No renumbering around a skipped exposure. Only the manager requires
    # contiguous, representable priors, checked separately when making a plan.
    previous = 0.0
    for v in ledger.views:
        require(
            v.prior_e_A2 >= previous
            or math.isclose(v.prior_e_A2, previous, abs_tol=1e-7),
            "pre-exposure omits an earlier SerialEM dose",
        )
        previous = v.prior_e_A2 + v.dose_e_A2


def _check_exposure(ledger: Ledger, key: str, value: float) -> None:
    prior = 0.0
    for v in ledger.views:
        dose = value * (v.movie_frames if key == "dose-per-movie-frame" else 1)
        _number(dose, v.dose_e_A2, "dose override")
        _number(prior, v.prior_e_A2, "physical prior dose")
        prior += dose


class Result(Record):
    format: Literal["wedge.relion-serialem/1"] = "wedge.relion-serialem/1"
    operation: Literal["relion.serialem"] = "relion.serialem"
    view_ids: tuple[Name, ...]
    assets: tuple[Asset, Asset]
    ledger: Ledger
    tomogram_name: Name
    optics_group_name: Token
    defocus_hand: Literal[-1, 1]
    dose_option: Literal["dose-per-movie-frame", "dose-per-tilt-image"]
    dose_value_e_A2: Positive

    @model_validator(mode="after")
    def associations(self) -> Self:
        require(
            self.view_ids == tuple(v.id for v in self.ledger.views),
            "SerialEM view identities changed",
        )
        require(
            tuple(a.path for a in self.assets)
            == ("out/tilt_series.star", f"out/tilt_series/{self.tomogram_name}.star"),
            "SerialEM result paths disagree",
        )
        _check_exposure(self.ledger, self.dose_option, self.dose_value_e_A2)
        return self


def _match(row: dict[str, str], expected: dict[str, str | int | float]) -> None:
    require(row.keys() == expected.keys(), "unexpected SerialEM STAR labels")
    for k, v in expected.items():
        if isinstance(v, float):
            # The pinned starfile writer prints six decimal places.
            require(abs(float(row[k]) - v) <= 5.0001e-7, f"incorrect SerialEM {k}")
        else:
            require(row[k] == str(v), f"incorrect SerialEM {k}")


@dataclass(frozen=True)
class Plan:
    command: science.Command
    inputs: dict[str, str]
    sources: dict[str, science.Resource]
    controls: dict[str, bytes]
    ledger: Ledger
    tomogram_name: str
    optics_group_name: str
    inverted: bool
    dose_option: Literal["dose-per-movie-frame", "dose-per-tilt-image"]
    dose: float

    def read(self, directory: Path, log: str) -> Result:
        items: list[Asset] = []

        def read_table(path: str, block: str, n: int) -> list[dict[str, str]]:
            with (directory / path).open("rb") as f:
                raw = f.read(MAX_BLOCK + 1)
            blocks = relion_star.parse(raw)
            require(
                list(blocks) == [block] and len(blocks[block]) == n,
                "incomplete or wrong SerialEM series",
            )
            items.append(Asset(path=path, sha256=hashlib.sha256(raw).hexdigest()))
            return blocks[block]

        m = self.ledger
        corrected = m.branch == "full"
        series = self.tomogram_name
        path = f"out/tilt_series/{series}.star"
        header: dict[str, str | float | int] = {
            "TomoName": series,
            "TomoTiltSeriesStarFile": path,
            "Voltage": m.voltage_kV,
            "SphericalAberration": m.cs_mm,
            "AmplitudeContrast": m.amplitude_contrast,
            "MicrographOriginalPixelSize": m.pitch_A,
            "TomoHand": -1 if self.inverted else 1,
            "OpticsGroupName": self.optics_group_name,
        }
        if m.mtf:
            header["MtfFileName"] = m.mtf.file.path
        if corrected:
            header["TomoTiltSeriesPixelSize"] = m.pitch_A
        _match(read_table("out/tilt_series.star", "global", 1)[0], header)
        rows = read_table(path, series, len(m.views))
        for v, row in zip(m.views, rows, strict=True):
            expected: dict[str, str | float | int] = {
                "TomoNominalStageTiltAngle": v.tilt_deg,
                "TomoNominalTiltAxisAngle": m.axis_deg,
                "MicrographPreExposure": v.prior_e_A2,
            }
            if v.target_defocus_um is not None:
                expected["TomoNominalDefocus"] = v.target_defocus_um
            if corrected:
                expected["MicrographName"] = v.image.path
            else:
                expected["MicrographMovieName"] = v.image.path
                expected["TomoTiltMovieFrameCount"] = v.movie_frames
            _match(row, expected)
        return Result(
            view_ids=tuple(v.id for v in m.views),
            assets=(items[0], items[1]),
            ledger=m,
            tomogram_name=series,
            optics_group_name=self.optics_group_name,
            defocus_hand=-1 if self.inverted else 1,
            dose_option=self.dose_option,
            dose_value_e_A2=self.dose,
        )


def _options(m: science.Member, key: str, params: storage.Record) -> Options:
    o = Options.model_validate(params)
    require(
        key == KEY
        and m.stage == ("views" if o.images_are_motion_corrected else "movies"),
        "SerialEM requires the declared raw-movie or corrected-image branch",
    )
    require(
        (MTF_ROLE in m.resources()) == bool(o.use_mtf),
        "use_mtf must explicitly match the supplied MTF companion",
    )
    return o


def plan(root: Path, m: science.Member, key: str, params: storage.Record) -> Plan:
    o = _options(m, key, params)
    md = _meta(m)
    raw_mtf = None
    if o.use_mtf:
        with snapshot.open_asset(root, m.resources()[MTF_ROLE]) as stream:
            raw_mtf = stream.read(MAX_BLOCK + 1)
    with snapshot.open_asset(root, md) as stream:
        ledger = _ledger(m, stream.read(MAX_BLOCK + 1), raw_mtf)
    hand = m.optics.defocus_hand
    inverted = o.invert_defocus_handedness
    if inverted is None:
        require(
            hand != "unknown",
            "specify invert_defocus_handedness when defocus hand is unknown",
        )
        inverted = hand == "negative"
    require(
        hand == "unknown" or inverted == (hand == "negative"),
        "defocus hand conflicts with calibration",
    )
    name = Path(ledger.mdoc.path).stem
    if o.prefix is not None:
        name = o.prefix + "_" + name
    require(
        any(name in Path(v.image.path).name.split(".")[0] for v in ledger.views),
        "SerialEM would omit the unmatched series name or prefix",
    )
    mode: Literal["dose-per-movie-frame", "dose-per-tilt-image"] = "dose-per-tilt-image"
    dose = o.dose_per_tilt_image or ledger.views[0].dose_e_A2
    if o.dose_per_movie_frame is not None:
        mode = "dose-per-movie-frame"
        dose = o.dose_per_movie_frame
        for v in m.views:
            assert v.frames
            if v.frames.dose_e_A2:
                for value in v.frames.dose_e_A2:
                    _number(value, dose, "uniform movie-frame dose")
    _check_exposure(ledger, mode, dose)
    p: dict[str, JsonValue] = {
        "mdoc-file-pattern": ledger.mdoc.path,
        "tilt-image-movie-pattern": ledger.branch + "/*.mrc",
        "output-directory": "out",
        "nominal-tilt-axis-angle": ledger.axis_deg,
        "nominal-pixel-size": ledger.pitch_A,
        "voltage": ledger.voltage_kV,
        "spherical-aberration": ledger.cs_mm,
        "amplitude-contrast": ledger.amplitude_contrast,
        "optics-group-name": o.optics_group_name,
        "images-are-motion-corrected": o.images_are_motion_corrected,
        "invert-defocus-handedness": inverted,
        mode: dose,
    }
    if ledger.mtf:
        p["mtf-file"] = ledger.mtf.file.path
    if o.prefix:
        p["prefix"] = o.prefix
    cmd = relion_options.compile(
        Settings(
            format="wedge.native-settings/1",
            package="RELION",
            build="5.1.1 e7823d2",
            tool=relion_options.IMPORT,
            parameters=p,
        )
    )
    assets = m.resources()
    sources = {ledger.mdoc.path: md}
    if ledger.mtf:
        sources[ledger.mtf.file.path] = assets[MTF_ROLE]
    by_id = {v.id: v for v in m.views}
    for row in ledger.views:
        v = by_id[row.id]
        role = v.frames.movie if v.frames else v.image
        assert role
        sources[row.image.path] = assets[role]
    return Plan(
        science.Command(program=cmd.program, arguments=cmd.argv),
        {f.role: f.sha256 for f in sources.values()},
        sources,
        {},
        ledger,
        name,
        o.optics_group_name,
        inverted,
        mode,
        dose,
    )


def space(m: science.Member, key: str, params: storage.Record) -> tuple[int, int]:
    _options(m, key, params)
    require(m.frame is not None, "missing detector")
    assert m.frame
    retained = (16 << 20) + 4096 * len(m.views)
    staged = _meta(m).size or MAX_BLOCK
    roles = m.resources()
    if MTF_ROLE in roles:
        staged += roles[MTF_ROLE].size or MAX_BLOCK
    for v in m.views:
        r = v.frames.movie if v.frames else v.image
        if not r:
            raise ValueError("missing SerialEM image")
        staged += roles[r].size or 1024 + 4 * math.prod(m.frame.xy) * (
            v.frames.count if v.frames else 1
        )
    return retained, staged + retained
