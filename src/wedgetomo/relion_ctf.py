"""RELION tilt-series CTF estimation with explicit delegated CTFFIND records."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

import numpy as np
from pydantic import Field, NegativeFloat, field_validator, model_validator

from . import relion_movie as film
from . import relion_options, relion_star, science, storage
from .geometry import require
from .measured import Asset, Name, Pair, Positive, Record, Size

KEY: Literal["relion.ctffind"] = "relion.ctffind"
KEY5: Literal["relion.ctffind5"] = "relion.ctffind5"
Operation = Literal["relion.ctffind", "relion.ctffind5"]
Worker = Literal["4.1.14", "5.0.2"]
GLOBAL = "ctf/tilt_series_ctf.star"
TABLE = "ctf/views.star"
SPECTRA = "ctf/power_spectra_fits.star"


class Options(Record):
    """Controls for fresh per-view estimates on known unweighted projections."""

    Box: Size = 512
    ResMin: Positive = Field(
        default=30.0,
        le=50.0,
        description="Minimum resolution in Å. This profile explicitly uses 30 Å because CTFFIND 4.1.14 rejects RELION's default of 100 Å.",
    )
    ResMax: Positive = 7.0
    dFMin: Positive = 10000.0
    dFMax: Positive = 50000.0
    FStep: Positive = 250.0
    dAst: science.Nonnegative = 0.0
    ctfWin: int = -1
    exp_factor_dose: science.Nonnegative = 100.0
    nominal_view_ids: tuple[Name, ...] | None = Field(default=None, min_length=1)
    nominal_defocus_um: tuple[NegativeFloat, ...] | None = Field(
        default=None,
        min_length=1,
        description="Nominal negative defocus in µm in the order of nominal_view_ids",
    )
    localsearch_nominal_defocus: science.Nonnegative | None = None
    do_phaseshift: bool = False
    phase_min: float | None = None
    phase_max: float | None = None
    phase_step: Positive | None = None
    tilt_search: Literal[False] = False
    fast_search: bool = False
    ice_min: Positive = 0.25
    ice_max: Positive = 0.28

    @field_validator("nominal_view_ids", "nominal_defocus_um", mode="before")
    @classmethod
    def _sequence(cls, value: object) -> object:
        return tuple(value) if isinstance(value, list) else value

    @property
    def nominal(self) -> dict[str, float] | None:
        if self.nominal_view_ids is None or self.nominal_defocus_um is None:
            return None
        return dict(zip(self.nominal_view_ids, self.nominal_defocus_um, strict=True))

    @property
    def phase_range(self) -> tuple[float, float, float] | None:
        if not self.do_phaseshift:
            return None
        return (
            0.0 if self.phase_min is None else self.phase_min,
            180.0 if self.phase_max is None else self.phase_max,
            self.phase_step or 10.0,
        )

    @property
    def margin_A(self) -> float:
        if self.localsearch_nominal_defocus is not None:
            return self.localsearch_nominal_defocus
        return 10000.0 if self.nominal_defocus_um else 0.0

    @model_validator(mode="after")
    def _intervals(self) -> Self:
        require(
            self.ice_min < self.ice_max
            and self.ResMin > self.ResMax
            and self.dFMin < self.dFMax,
            "invalid RELION frequency, resolution or defocus interval",
        )
        require(
            128 <= self.Box <= 1024
            and self.Box % 2 == 0
            and (self.ctfWin == -1 or self.ctfWin >= self.Box and self.ctfWin % 2 == 0),
            "use an even CTFFIND box and a matching or larger even crop",
        )
        require(
            (self.margin_A > 0)
            == (self.nominal_defocus_um is not None)
            == (self.nominal_view_ids is not None)
            and len(self.nominal_defocus_um or ())
            == len(self.nominal_view_ids or ())
            == len(set(self.nominal_view_ids or ())),
            "local search requires negative nominal defocus per included view and a positive range",
        )
        if self.phase_range is not None:
            a, b, step = self.phase_range
            require(
                0 <= a < b <= 180 and step <= b - a,
                "phase search needs ordered degree limits and a positive step",
            )
        else:
            require(
                self.phase_min is self.phase_max is self.phase_step is None,
                "phase controls require do_phaseshift",
            )
        return self


class Search(Record):
    view_id: Name
    min_defocus_A: Positive
    max_defocus_A: Positive
    max_resolution_A: Positive
    resolution_capped: bool


def search(view: film.View, p: Options) -> Search:
    lower, upper = p.dFMin, p.dFMax
    if p.margin_A > 0:
        if view.nominal_defocus_um is None or view.nominal_defocus_um >= 0:
            raise ValueError("missing negative nominal defocus for local search")
        centre = -1e4 * view.nominal_defocus_um
        lower = max(lower, centre - p.margin_A)
        # ctffind_runner.cpp leaves the upper local bound unclamped.
        upper = centre + p.margin_A
    require(
        lower < upper and p.FStep <= upper - lower,
        "empty local defocus range or search step too large",
    )
    resolution = p.ResMax
    capped = False
    if p.exp_factor_dose > 0:
        cap = 0.9 * p.ResMin
        exponent = view.prior_e_A2 / p.exp_factor_dose
        capped = exponent >= math.log(cap / p.ResMax)
        resolution = cap if capped else p.ResMax * math.exp(exponent)
    return Search(
        view_id=view.id,
        min_defocus_A=lower,
        max_defocus_A=upper,
        max_resolution_A=resolution,
        resolution_capped=capped,
    )


class Fit(Record):
    """Positive underfocus principal values and additional phase in radians."""

    u_A: Positive
    v_A: Positive
    azimuth_deg: float
    phase_rad: float
    correlation: float
    resolution_A: Positive | None

    def directional_A(self, angle_deg: float) -> float:
        require(math.isfinite(angle_deg), "expected a finite azimuth")
        phi = math.radians(angle_deg - self.azimuth_deg)
        return self.u_A * math.cos(phi) ** 2 + self.v_A * math.sin(phi) ** 2


def star_value(value: float) -> float:
    """Predict the pinned manager's CTFFIND textToFloat and STAR serialization.

    RELION metadata_table.cpp reserves one of twelve characters for a minus
    sign. Keep the independent, unrounded CTFFIND report in Fit.
    """
    v = float(np.float32(value))
    style = "e" if 0 < abs(v) < 0.001 or abs(v) > 100000 else "f"
    return float(format(v, f".{5 if v < 0 else 6}{style}"))


class Fit5(Fit):
    """Raw columns 8–10 in CTFFIND 5.0.2. All three searches are disabled."""

    raw_tilt_axis_deg: float
    raw_tilt_deg: float
    raw_thickness_A: float

    @model_validator(mode="after")
    def _disabled(self) -> Self:
        require(
            self.raw_tilt_axis_deg == self.raw_tilt_deg == self.raw_thickness_A == 0,
            "unexpected CTFFIND 5.0.2 tilt or thickness estimate",
        )
        return self


class Estimate(Record):
    search: Search
    fit: Fit5 | Fit
    reported_resolution_A: Positive
    reported_phase_deg: float | None
    ice_ring_density: science.Nonnegative
    sampled_band_inv_A: Pair | None
    band_samples: science.Index0
    exceeds_axial_nyquist: bool
    manager_script: Asset
    manager_input: Asset
    worker_input: Asset
    worker_log: Asset
    worker_result: Asset
    profiles: Asset
    diagnostic: Asset
    notes: tuple[Name, ...]
    fitting_pixel_A: Positive | None = Field(
        default=None,
        description="Pixel size for fitting as printed by CTFFIND, in Å/px",
    )
    aliasing_from_A: Positive | None = Field(
        default=None,
        description="CTFFIND's estimate of where aliasing becomes apparent, in Å",
    )


def _definitions(version: Worker, phase: bool) -> tuple[str, ...]:
    if version == "4.1.14":
        detail = "CTFFIND 4.1.14 omits the sample tilt question. RELION's tilt=no answers the expert prompt. The final no is unused. Both input streams are unchanged."
    elif phase:
        detail = "CTFFIND 5.0.2 omits the tilt question during phase search. The manager's last two no answers disable thickness and expert mode. The worker input is unchanged."
    else:
        detail = "CTFFIND 5.0.2 uses RELION's last two no answers for tilt and thickness. WedgeTomo appends one no to disable expert mode."
    if version == "5.0.2":
        detail += " The raw tilt axis, tilt angle and thickness columns are unused zero placeholders. RELION omits them from the STAR table."
    return (
        "Fresh estimates on unweighted inputs. No CTF correction is applied. Underfocus is positive in Å. The U axis runs from +column toward +row modulo 180°. A spectrum alone cannot determine specimen hand.",
        "CTFFIND reports a cross-correlation score and an estimated fit limit in Å. This diagnostic alone cannot establish resolution. RELION caps CtfMaxResolution at 25 Å, including an infinite fit limit.",
        "CtfIceRingDensity sums absolute rotational-average values in the requested reciprocal interval. It depends on profile normalization and band choice. Corner frequencies can exceed axial Nyquist.",
        "The worker's additional phase is in radians. RELION stores degrees only when fitting phase.",
        detail,
        "RELION 5.1.1 e7823d2 ctffind_runner.cpp lines 425–469, 572–595, 738–796 and 944–1024 define the manager fields. Worker .txt and _avrot.txt files identify raw fitted quantities and radial profiles.",
    )


class Result(Record):
    format: Literal["wedge.relion-ctffind/1"] = "wedge.relion-ctffind/1"
    operation: Operation = KEY
    options: Options
    calibration: film.Calibration
    engine: Literal["CTFFIND CPU"] = "CTFFIND CPU"
    worker_version: Worker = "4.1.14"
    manager: Literal["RELION 5.1.1 e7823d2"] = "RELION 5.1.1 e7823d2"
    series: Asset
    table: Asset
    spectra: Asset
    pdf: Asset
    estimates: tuple[Estimate, ...]
    definitions: tuple[Name, ...] = _definitions("4.1.14", False)

    @property
    def view_ids(self) -> tuple[str, ...]:
        return tuple(item.search.view_id for item in self.estimates)

    @property
    def assets(self) -> tuple[Asset, ...]:
        files = [self.series, self.table, self.spectra, self.pdf]
        for item in self.estimates:
            files.extend(
                (
                    item.manager_script,
                    item.manager_input,
                    item.worker_input,
                    item.worker_log,
                    item.worker_result,
                    item.profiles,
                    item.diagnostic,
                )
            )
        return tuple(files)

    @model_validator(mode="after")
    def _coverage(self) -> Self:
        five = self.operation == KEY5
        require(
            (self.worker_version == "5.0.2") == five
            and all(isinstance(i.fit, Fit5) == five for i in self.estimates),
            "CTFFIND worker version and fit fields disagree with the requested operation",
        )
        require(
            tuple(search(v, self.options) for v in self.calibration.views)
            == tuple(i.search for i in self.estimates),
            "CTFFIND estimates do not match selected acquisitions and search bounds",
        )
        for v in self.estimates:
            require(
                self.options.do_phaseshift == (v.reported_phase_deg is not None)
                and (
                    v.reported_phase_deg is None
                    or film.within(v.reported_phase_deg, math.degrees(v.fit.phase_rad))
                )
                and film.within(
                    v.reported_resolution_A, min(25.0, v.fit.resolution_A or 999.0)
                ),
                "missing or inconsistent CTFFIND phase or resolution",
            )
        return self


def _prompts(
    stem: str, c: film.Calibration, p: Options, s: Search, version: Worker = "4.1.14"
) -> list[tuple[str, str | float]]:
    """Question order of the pinned worker, independent of the manager script."""
    source = stem + ("_win" if p.ctfWin > 0 else "") + ".mrc"
    fields: list[tuple[str, str | float]] = [
        ("Input image file name", source),
        ("Output diagnostic image file name", stem + ".ctf"),
        ("Pixel size", c.pitch_A),
        ("Acceleration voltage", c.voltage_kV),
        ("Spherical aberration", c.cs_mm),
        ("Amplitude contrast", c.amplitude_contrast),
        ("Size of amplitude spectrum to compute", p.Box),
        ("Minimum resolution", p.ResMin),
        ("Maximum resolution", s.max_resolution_A),
        ("Minimum defocus", s.min_defocus_A),
        ("Maximum defocus", s.max_defocus_A),
        ("Defocus search step", p.FStep),
        ("Do you know what astigmatism is present?", "no"),
        ("Slower, more exhaustive search?", "no" if p.fast_search else "yes"),
        ("Use a restraint on astigmatism?", "yes"),
        ("Expected (tolerated) astigmatism", p.dAst),
        ("Find additional phase shift?", "yes" if p.do_phaseshift else "no"),
    ]
    if p.phase_range:
        a, b, step = map(math.radians, p.phase_range)
        fields.extend(
            [
                ("Minimum phase shift (rad)", a),
                ("Maximum phase shift (rad)", b),
                ("Phase shift search step", step),
            ]
        )
    if version == "5.0.2":
        if not p.do_phaseshift:
            fields.append(("Determine sample tilt?", "no"))
        # This is the spelling in the pinned worker's scripted output.
        fields.append(("Determine samnple thickness?", "no"))
    fields.append(("Do you want to set expert options?", "no"))
    return fields


def _dialogue(
    stem: str,
    c: film.Calibration,
    p: Options,
    s: Search,
    script: str,
    manager: str,
    worker: str,
    log: str,
    version: Worker = "4.1.14",
) -> str:
    """Compare both original streams to the scripted questions and the request."""
    five = version == "5.0.2"
    extra = "no\n" if five and not p.do_phaseshift else ""
    require(
        script
        == f"#!/usr/bin/env /bin/sh\nenv LC_ALL=C ctffind > {stem}_ctffind4.log << EOF\n{manager}EOF\nexit 0\n"
        and worker == manager + extra,
        "CTFFIND control script and recorded streams disagree",
    )
    before, marker, body = log.partition("Mode : Scripted")
    require(
        marker
        and re.search(rf"^\s*Version : {re.escape(version)}\s*$", before, re.MULTILINE),
        f"expected scripted CTFFIND {version}",
    )
    prompts = _prompts(stem, c, p, s, version)
    echo, end, _ = body.partition(
        "Input file looks OK, proceeding" if five else "File name: "
    )
    lines = echo.strip().splitlines()
    answers = worker.splitlines()
    require(
        end
        and len(lines) == len(prompts)
        and len(answers) == len(prompts) + (0 if five else 1)
        and answers[-1] == "no",
        "incomplete or unexpected CTFFIND prompt sequence",
    )
    for (question, value), line, answer in zip(
        prompts, lines, answers[: len(prompts)], strict=True
    ):
        title, sep, actual = line.partition(" : ")
        require(
            sep and title.strip() == question, f"missing CTFFIND question {question}"
        )
        film.check({question: answer}, **{question: value})
        film.check({question: actual.strip()}, **{question: value})
    return answers[0]


def _diagnostics(log: str) -> tuple[float | None, float | None]:
    """Read the worker's rounded, optional real-space diagnostics."""

    def value(field: str) -> float | None:
        m = re.search(rf"^{field}\s*:\s*([0-9.]+) Angstroms", log, re.MULTILINE)
        return float(m[1]) if m and float(m[1]) > 0 else None

    return value("Pixel size for fitting"), value("CTF aliasing apparent from")


def _fit(data: str, source: str, phase: bool, version: Worker = "4.1.14") -> Fit:
    lines = data.splitlines()
    require(
        len(lines) == 6
        and lines[0].startswith(f"# Output from CTFFind version {version},")
        and lines[1] == f"# Input file: {source} ; Number of micrographs: 1"
        and lines[4].startswith("# Columns: "),
        "missing or mismatched CTFFIND result",
    )
    fields = lines[5].split()
    require(
        len(fields) == (10 if version == "5.0.2" else 7) and float(fields[0]) == 1.0,
        f"expected one CTFFIND {version} result row",
    )
    u, v, a, rad, cc = map(float, fields[1:6])
    require(phase or rad == 0.0, "unexpected additional phase from CTFFIND")
    fit = Fit(
        u_A=u,
        v_A=v,
        azimuth_deg=a,
        phase_rad=rad,
        correlation=cc,
        resolution_A=None if fields[6] == "inf" else float(fields[6]),
    )
    if version == "4.1.14":
        return fit
    return Fit5(
        **fit.model_dump(),
        raw_tilt_axis_deg=float(fields[7]),
        raw_tilt_deg=float(fields[8]),
        raw_thickness_A=float(fields[9]),
    )


def _band(
    data: str, source: str, p: Options, version: Worker = "4.1.14"
) -> tuple[float, int, Pair | None]:
    """Reproduce the single-precision comparisons in ctffind_runner.cpp:992–1024."""
    lines = data.splitlines()
    require(
        len(lines) == 11
        and lines[0].startswith(f"# Output from CTFFind version {version},")
        and lines[1] == f"# Input file: {source} ; Number of micrographs: 1"
        and lines[4].startswith("# 6 lines per micrograph:"),
        "missing CTFFIND rotational profiles",
    )
    profiles = np.asarray([row.split() for row in lines[5:]], dtype=np.float32)
    f = profiles[0]
    require(
        profiles.shape[1] >= 2
        and np.isfinite(profiles).all()
        and f[0] == 0
        and np.all(np.diff(f) > 0),
        "invalid CTFFIND frequencies or rotational profiles",
    )
    left = int(f.searchsorted(np.float32(p.ice_min)))
    right = int(f.searchsorted(np.float32(p.ice_max), side="right"))
    # RELION sums only if it finds the first sample above the upper edge.
    if not 0 < left < right < len(f):
        return 0.0, 0, None
    return (
        math.fsum(abs(float(v)) for v in profiles[1, left:right]),
        right - left,
        (float(f[left]), float(f[right - 1])),
    )


@dataclass(frozen=True)
class Plan:
    command: science.Command
    inputs: dict[str, str]
    sources: dict[str, science.Resource]
    controls: dict[str, bytes]
    calibration: film.Calibration
    options: Options
    operation: Operation = KEY

    @property
    def worker_version(self) -> Worker:
        return "5.0.2" if self.operation == KEY5 else "4.1.14"

    def _estimate(self, folder: Path, view: film.View, row: dict[str, str]) -> Estimate:
        p, c = self.options, self.calibration
        stem = "ctf/images/" + view.label
        s = search(view, p)

        def raw(suffix: str) -> str:
            return film.text(folder, stem + suffix)

        def artifact(suffix: str) -> Asset:
            return film.asset(folder, stem + suffix)

        worker_log = raw("_ctffind4.log")
        source = _dialogue(
            stem,
            c,
            p,
            s,
            raw("_ctffind4.com"),
            raw(".manager.stdin"),
            raw(".worker.stdin"),
            worker_log,
            self.worker_version,
        )
        pixel, aliasing = _diagnostics(worker_log)
        fit = _fit(raw(".txt"), source, p.do_phaseshift, self.worker_version)
        density, count, span = _band(raw("_avrot.txt"), source, p, self.worker_version)
        film.check(
            row,
            CtfImage=stem + ".ctf:mrc",
            DefocusU=fit.u_A,
            DefocusV=fit.v_A,
            CtfAstigmatism=abs(fit.u_A - fit.v_A),
            DefocusAngle=star_value(fit.azimuth_deg),
            CtfFigureOfMerit=star_value(fit.correlation),
            CtfIceRingDensity=density,
            CtfMaxResolution=min(fit.resolution_A or 999.0, 25.0),
        )
        phase = None
        if p.do_phaseshift:
            film.check(row, PhaseShift=math.degrees(fit.phase_rad))
            phase = float(row["PhaseShift"])
        else:
            require("PhaseShift" not in row, "unexpected RELION phase result")
        notes = []
        if s.resolution_capped:
            notes.append(
                "RELION capped the dose-dependent search limit at 90% of ResMin."
            )
        if s.max_defocus_A > p.dFMax:
            notes.append("The upper nominal search bound exceeds the global dFMax.")
        if (
            min(fit.u_A, fit.v_A) < s.min_defocus_A
            or max(fit.u_A, fit.v_A) > s.max_defocus_A
        ):
            notes.append(
                "Refined principal defocus outside the search interval. Inspect the diagnostic."
            )
        if fit.resolution_A is None or fit.resolution_A > 25:
            notes.append("RELION clipped the worker fit limit to 25 Å.")
        if fit.resolution_A is not None and fit.resolution_A < 2 * c.pitch_A:
            notes.append(
                "The worker fit limit is finer than axial Nyquist. Do not infer isotropic resolution."
            )
        if not count:
            notes.append(
                "No complete frequency band. The manager reports zero without measuring this interval."
            )
        beyond = p.ice_max > 0.5 / c.pitch_A
        if beyond:
            notes.append("The requested band extends beyond axial Nyquist.")
        return Estimate(
            search=s,
            fit=fit,
            reported_resolution_A=float(row["CtfMaxResolution"]),
            reported_phase_deg=phase,
            fitting_pixel_A=pixel,
            aliasing_from_A=aliasing,
            ice_ring_density=float(row["CtfIceRingDensity"]),
            band_samples=count,
            sampled_band_inv_A=span,
            exceeds_axial_nyquist=beyond,
            manager_script=artifact("_ctffind4.com"),
            manager_input=artifact(".manager.stdin"),
            worker_input=artifact(".worker.stdin"),
            worker_log=artifact("_ctffind4.log"),
            worker_result=artifact(".txt"),
            profiles=artifact("_avrot.txt"),
            diagnostic=film.image(folder, stem + ".ctf", (p.Box, p.Box), None),
            notes=tuple(notes),
        )

    def read(self, directory: Path, log: str) -> Result:
        require(
            "Using CTFFIND executable in: ctffind" in log
            and "Done! Written out: " + GLOBAL in log,
            "missing RELION CTFFIND completion",
        )
        rows = self.calibration.output(directory, GLOBAL)
        fits = relion_star.read(directory / SPECTRA).get("", [])
        require(
            fits
            == [
                {k: v for k, v in row.items() if k != "MicrographName"} for row in rows
            ],
            "CTFFIND power spectrum index disagrees with the tilt series",
        )
        estimates = tuple(
            self._estimate(directory, v, row)
            for v, row in zip(self.calibration.views, rows, strict=True)
        )
        return Result(
            operation=self.operation,
            worker_version=self.worker_version,
            definitions=_definitions(self.worker_version, self.options.do_phaseshift),
            options=self.options,
            calibration=self.calibration,
            series=film.asset(directory, GLOBAL),
            table=film.asset(directory, TABLE),
            spectra=film.asset(directory, SPECTRA),
            pdf=film.pdf(directory, "ctf/logfile.pdf"),
            estimates=estimates,
        )


def _validate(
    m: science.Member, key: str, params: storage.Record
) -> tuple[film.Inputs, Options]:
    from . import image_steps

    require(key in (KEY, KEY5), "unknown RELION CTFFIND operation")
    p = Options.model_validate(params)
    image_steps.separate_views(m)
    applied = m.applied("unweighted")
    require(
        "motion" in applied
        and set(applied) <= {"gain", "motion"}
        and all(not v.focus for v in m.views),
        "use unweighted motion-corrected projections without prior CTF results",
    )
    job = film.prepare(m, False, p.nominal)
    c = job.calibration
    require(
        max(p.ctfWin, p.Box) <= min(c.xy)
        and max(c.xy) <= 4096
        and all(n % 2 == 0 for n in c.xy),
        "CTFFIND crop and box must fit the even detector dimensions",
    )
    require(p.ResMax >= 2 * c.pitch_A, "CTFFIND search extends beyond detector Nyquist")
    for view in c.views:
        limits = search(view, p)
        require(
            limits.max_resolution_A >= 2 * c.pitch_A,
            "dose-adjusted search extends beyond detector Nyquist",
        )
    return job, p


def plan(root: Path, m: science.Member, key: str, params: storage.Record) -> Plan:
    job, p = _validate(m, key, params)
    args = p.model_dump(
        mode="json",
        exclude_none=True,
        exclude={"nominal_view_ids", "nominal_defocus_um"},
    )
    args["localsearch_nominal_defocus"] = p.margin_A
    cmd = film.command(
        relion_options.CTF, o="ctf/", is_ctffind4=True, ctffind_exe="ctffind", **args
    )
    return Plan(
        cmd,
        job.inputs,
        job.sources,
        job.calibration.controls(),
        job.calibration,
        p,
        KEY5 if key == KEY5 else KEY,
    )


def space(m: science.Member, key: str, params: storage.Record) -> tuple[int, int]:
    job, p = _validate(m, key, params)
    if any(not r.size for r in job.sources.values()):
        raise ValueError("missing unweighted image size")
    staged = sum(r.size or 0 for r in job.sources.values())
    # One .ctf per view, plus worker text, STAR tables, plots and report.
    retained = (1024 + 4 * p.Box**2 + 4 * film.MIB) * len(
        job.calibration.views
    ) + 16 * film.MIB
    crop = 1024 + 4 * p.ctfWin**2 if p.ctfWin > 0 else 0
    return retained, staged + crop + retained
