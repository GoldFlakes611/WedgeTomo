"""Read the native AreTomo3 2.2.2 alignment, its observations and IMOD export.

SEC is one-based in the staged stack. The local and trajectory tables use a
separate zero-based compact index. All shifts are in unbinned detector pixels.
"""

import hashlib
import math
import os
import re
from pathlib import Path
from typing import Annotated, Literal, Self

import mrcfile
import numpy as np
from pydantic import Field, model_validator

from .geometry import Point, require
from .measured import XY, Angle, Name, Pair, Positive, Record, Sha, Size, Transform

Index = Annotated[int, Field(ge=0)]
Nonnegative = Annotated[float, Field(ge=0)]
Axis = Annotated[float, Field(ge=-180, le=180)]
PRECISION = 0.00501  # half a last printed unit for two-decimal native text


class Section(Record):
    id: Name
    source_section: Index
    acquisition: Index
    angle_deg: Angle
    dose_e_A2: Nonnegative


class Inputs(Record):
    xy: XY
    pitch_A: Positive
    axis_deg: Axis
    sections: tuple[Section, ...]

    @model_validator(mode="after")
    def identities(self) -> Self:
        n = len(self.sections)
        require(
            n >= 2
            and len({v.id for v in self.sections}) == n
            and len({v.source_section for v in self.sections}) == n
            and len({v.acquisition for v in self.sections}) == n,
            "expected distinct source IDs, sections and acquisition ranks",
        )
        return self

    def ranks(self, base: int) -> tuple[int, ...]:
        order = sorted(self.sections, key=lambda item: item.acquisition)
        by_id = {v.id: k for k, v in enumerate(order, base)}
        return tuple(by_id[v.id] for v in self.sections)


class Patch(Record):
    index: Index
    center_px: Pair
    shift_px: Pair
    good: float

    @model_validator(mode="after")
    def native_flag(self) -> Self:
        # SetBad stores 0/1. CLoadAlignFile rounds the flag before reuse.
        require(self.good in (0, 1), "ambiguous local validity flag")
        return self


class _Tilt(Record):
    sec: Size
    angle_deg: float


class Dark(_Tilt):
    index: Index


class View(_Tilt):
    compact: Index
    rank: Index
    axis_deg: Axis
    shift_px: Pair
    patches: tuple[Patch, ...]

    @property
    def transform(self) -> Transform:
        """Global raw to aligned, with the native origin and no gauge removal."""
        a = math.radians(self.axis_deg)
        c, s = math.cos(a), math.sin(a)
        x, y = self.shift_px
        return Transform(matrix=(c, s, -s, c), shift_px=(-c * x - s * y, s * x - c * y))

    def local_px(self, xy: XY, point: Pair) -> Pair:
        """Residual in raw axes, evaluated before adding the global shift."""
        u, v = point
        nx, ny = xy
        x = y = total = 0.0
        available = False
        for patch in self.patches:
            if patch.good < 0.9:
                continue
            available = True
            cx, cy = patch.center_px
            weight = math.exp(-100 * (((u - cx) / nx) ** 2 + ((v - cy) / ny) ** 2))
            x += weight * patch.shift_px[0]
            y += weight * patch.shift_px[1]
            total += weight
        if not available:
            return 0.0, 0.0
        require(total > 0, "local evaluation outside the supported field")
        return x / total, y / total

    def raw_px(self, xy: XY, aligned: Pair) -> Pair:
        angle = math.radians(self.axis_deg)
        c, s = math.cos(angle), math.sin(angle)
        u, v = aligned
        x, y = c * u - s * v, s * u + c * v
        dx, dy = self.local_px(xy, (x, y))
        return x + dx + self.shift_px[0], y + dy + self.shift_px[1]


def _gauge(rows: tuple[View, ...]) -> tuple[Point, float]:
    """Fix only the common specimen origin using the signed tilt operators."""
    require(len(rows) >= 2, "insufficient native views")
    a = np.radians([row.angle_deg for row in rows])
    design = np.zeros((2 * len(rows), 3))
    design[0::2, 0] = np.cos(a)
    design[0::2, 2] = np.sin(a)
    design[1::2, 1] = 1
    shifts = np.array([row.transform.shift_px for row in rows]).reshape(-1)
    g, _, rank, singular = np.linalg.lstsq(design, shifts, rcond=None)
    require(
        rank == 3 and singular[0] <= 10 * singular[-1], "ill-conditioned ALN geometry"
    )
    return (float(g[0]), float(g[1]), float(g[2])), float(singular[0] / singular[-1])


class Model(Record):
    inputs: Inputs
    aln_sha256: Sha
    tlt_sha256: Sha
    rank_base: Literal[0, 1]
    rows: tuple[View, ...]
    dark: tuple[Dark, ...]
    num_patches: Index
    alpha_deg: float
    beta_deg: float
    thickness_px: Index
    gauge_px: Point
    condition: Positive

    @property
    def secs(self) -> tuple[int, ...]:
        return tuple(row.sec for row in self.rows)

    @property
    def excluded_secs(self) -> tuple[int, ...]:
        return tuple(d.sec for d in self.dark)

    @property
    def aligned_xy(self) -> XY:
        # CCorrectUtil::CalcAlignedSize uses 3.14 and the first view.
        axis = self.rows[0].axis_deg
        x, y = self.inputs.xy
        return (y, x) if abs(math.sin(axis * 3.14 / 180)) > 0.707 else (x, y)

    @model_validator(mode="after")
    def complete(self) -> Self:
        n = len(self.inputs.sections)
        require(
            sorted(self.secs + self.excluded_secs) == list(range(1, n + 1)),
            "retained and dark SEC must partition the staged stack",
        )
        ranks = self.inputs.ranks(self.rank_base)
        for compact, row in enumerate(self.rows):
            require(
                row.compact == compact and row.rank == ranks[row.sec - 1],
                "wrong compact row or acquisition rank",
            )
            require(
                len(row.patches) == self.num_patches
                and all(p.index == k for k, p in enumerate(row.patches)),
                "incomplete or duplicate patch index",
            )
        for d in self.dark:
            require(d.index == d.sec - 1, "dark frame index disagrees with staged SEC")
        for view in (*self.rows, *self.dark):
            nominal = self.inputs.sections[view.sec - 1].angle_deg
            require(
                abs(view.angle_deg - nominal - self.alpha_deg) <= 2 * PRECISION,
                "native tilt differs from the signed input plus applied offset",
            )
        g, condition = _gauge(self.rows)
        require(
            math.dist(g, self.gauge_px) <= 1e-9
            and abs(self.condition - condition) <= 1e-9,
            "inconsistent signed ALN origin",
        )
        return self

    def view(self, sec: int) -> View:
        for row in self.rows:
            if row.sec == sec:
                return row
        raise ValueError("unknown or excluded SEC")

    def project_A(self, sec: int, xyz_A: Point) -> Pair:
        """Canonical centered specimen Å to centered continuous raw detector Å."""
        require(all(map(math.isfinite, xyz_A)), "nonfinite specimen coordinate")
        row = self.view(sec)
        pitch = self.inputs.pitch_A
        x, y, z = (a / pitch + b for a, b in zip(xyz_A, self.gauge_px, strict=True))
        theta = math.radians(row.angle_deg)
        u = x * math.cos(theta) + z * math.sin(theta)
        dx, dy = row.raw_px(self.inputs.xy, (u, y))
        return dx * pitch, dy * pitch

    def sample_index(
        self, sec: int, output_xy_px: tuple[int, int]
    ) -> tuple[int, int] | None:
        """GCorrPatchShift raster pull using printed ALN values, before binning.

        Native single precision and ALN rounding can change the last index near
        a cast boundary. Outside the raw aperture the worker uses random fill.
        """
        row = self.view(sec)
        x, y = output_xy_px
        w, h = self.aligned_xy
        require(0 <= x < w and 0 <= y < h, "output sample outside aligned aperture")
        nx, ny = self.inputs.xy
        dx, dy = row.raw_px((nx, ny), (x - (w - 1) / 2, y - (h - 1) / 2))
        # Native truncation adds another 0.5 after translating to edge coordinates.
        i, j = int(dx + nx / 2 + 0.5), int(dy + ny / 2 + 0.5)
        return (i, j) if 0 <= i < nx and 0 <= j < ny else None


class Observation(Record):
    compact: Index
    rank: Index
    angle_deg: float
    pitch_A: Positive
    dose_e_A2: Nonnegative
    axis_deg: float
    shift_px: Pair
    reliable_patches: Index
    local_rms_px: Nonnegative | None


class Match(Record):
    """An incremental projection match before axis rotation and Z correction."""

    compact: Index
    angle_deg: float
    shift_px: Pair


class AxisScore(Record):
    candidate_line: Index
    score: float


class Refinement(Record):
    """CFitPatchShifts axis and largest absolute update of a patch Z."""

    axis_deg: float
    max_delta_z_px: Nonnegative


class QC(Record):
    """Alignment-only diagnostics from the same launch.

    CTsMetrics reports peak raw shift and bad fractions over patches within
    30.9° and 90°. Reliable counts and residual RMS use native good flags.
    _AT_GL and _AT_LT paths preserve arbitrary filesystem bytes as hex.
    Projection matches are pre-rotation, incremental detector shifts in px.
    The paired patch index is None for a global pass and zero-based for locals.
    Common-line candidate indices are distinct from physical axis angles.
    The optional thickness profile contains the CC by binned depth index.
    """

    rank_base: Literal[0, 1]
    global_path_hex: Name
    local_path_hex: Name | None
    observations: tuple[Observation, ...]
    maximum_shift_px: Nonnegative
    bad_low_fraction: float
    bad_all_fraction: float
    prealignment_errors_px: tuple[float, ...]
    projection_passes: tuple[tuple[Match, ...], ...]
    projection_patches: tuple[Index | None, ...]
    refinements: tuple[Refinement, ...]
    axis_scores: tuple[AxisScore, ...]
    patch_targets_px: tuple[tuple[int, int], ...]
    patch_count_requested: Index
    reported_edges_px: tuple[int, int] | None
    thickness_cc: tuple[float, ...]


class Export(Record):
    """Native file relationships. The .com files are retained as diagnostics.

    The XF contains only global coefficients, or identity for aligned pixels.
    Local displacements remain in the ALN and are applied to mode 3 pixels.
    """

    mode: Annotated[int, Field(ge=1, le=3)]
    detector_source: Literal["original", "preprocessed", "aligned"]
    local_applied: bool
    newstack_input: Name
    newstack_output: Name
    newstack_transform: Name
    secs: tuple[int, ...]
    order_secs: tuple[int, ...]
    order_ranks: tuple[int, ...]
    order_angles_deg: tuple[float, ...]
    order_consistent: bool
    max_matrix_error: Nonnegative
    max_shift_error_px: Nonnegative


class Report(Record):
    """The primary volume uses all retained SEC, including SART initialization.

    The iterative SART updates alone use the nearest rows to ReconRange.
    A secondary SART volume also has an update selection for a WBP primary.
    """

    cmd: Annotated[int, Field(ge=0, le=4)]
    operation: Literal["fit", "reuse", "optics", "rotate"]
    model: Model
    qc: QC | None
    export: Export | None
    primary: Literal["WBP", "SART"] | None
    recon_range: Pair | None
    selection_secs: tuple[int, ...]
    initial_backprojection_secs: tuple[int, ...]
    sart_secs: tuple[int, ...]

    @model_validator(mode="after")
    def linked(self) -> Self:
        require(
            self.operation == ("fit", "fit", "reuse", "optics", "rotate")[self.cmd]
            and (self.qc is not None) == (self.cmd in (0, 1)),
            "inconsistent fit provenance",
        )
        if self.qc is not None:
            require(
                len(self.qc.observations) == len(self.model.rows), "trajectory length"
            )
            require(
                len(self.qc.projection_passes) == len(self.qc.projection_patches)
                and set(self.qc.projection_patches)
                == {None, *range(self.model.num_patches)},
                "projection matching pass missing for global fit or patch",
            )
            for row, obs in zip(self.model.rows, self.qc.observations, strict=True):
                require(
                    (row.compact, row.rank - self.model.rank_base)
                    == (obs.compact, obs.rank - self.qc.rank_base)
                    and sum(p.good >= 0.9 for p in row.patches) == obs.reliable_patches,
                    "trajectory differs from retained fit",
                )
        if self.export:
            expected = (
                tuple(range(1, len(self.model.inputs.sections) + 1))
                if self.export.mode == 1
                else self.model.secs
            )
            require(
                self.export.secs == expected
                and self.export.detector_source
                == ("original", "preprocessed", "aligned")[self.export.mode - 1]
                and self.export.local_applied
                == (self.export.mode == 3 and self.model.num_patches > 0),
                "export rows or applied corrections differ from retained fit",
            )
        expected = () if self.primary is None else self.model.secs
        expected_sart = (
            _sart(self.model, self.recon_range, fresh=self.cmd in (0, 1))
            if self.sart_secs
            else ()
        )
        require(
            (self.primary is None) == (self.cmd == 3)
            and (self.recon_range is None) == (self.cmd == 3)
            and (self.primary != "SART" or bool(self.sart_secs))
            and self.sart_secs == expected_sart
            and self.selection_secs == self.initial_backprojection_secs == expected,
            "reconstruction selection differs from fit",
        )
        return self


def project_A(report: Report, sec: int, xyz_A: Point) -> Pair:
    return report.model.project_A(sec, xyz_A)


def sample_index(
    report: Report, sec: int, output_xy_px: tuple[int, int]
) -> tuple[int, int] | None:
    return report.model.sample_index(sec, output_xy_px)


def _numbers(line: str, count: int, source: str) -> tuple[float, ...]:
    data = tuple(float(x) for x in line.split())
    require(
        len(data) == count and all(map(math.isfinite, data)),
        f"invalid numeric row in {source}",
    )
    return data


def _table(path: Path, count: int) -> list[tuple[float, ...]]:
    return [
        _numbers(line, count, path.name)
        for line in path.read_text("ascii").splitlines()
        if line.strip()
    ]


def _stack(
    path: Path,
    xy: XY,
    n: int,
    pitch: float,
    *,
    exported: tuple[float, ...] | None = None,
) -> None:
    """Header check only. The job owns partner identity and pixel verification."""
    with mrcfile.open(path, header_only=True) as image:
        h = image.header
        require(
            (h.nx, h.ny, h.nz) == (*xy, n)
            and h.mode == 2
            and (h.mapc, h.mapr, h.maps) == (1, 2, 3)
            and h.nsymbt >= 0
            and path.stat().st_size == 1024 + int(h.nsymbt) + math.prod(xy) * n * 4,
            f"incomplete or inconsistent detector layout in {path.name}",
        )
        require(
            all(abs(float(a) - pitch) <= 1e-5 for a in image.voxel_size.tolist()[:2]),
            f"detector sampling differs in {path.name}",
        )
        if exported is not None:
            # CSaveStack writes 32 floats per view, with the tilt in slot 0.
            require(int(h.nsymbt) == n * 128, "missing native export tilt records")
            with path.open("rb") as stream:
                stream.seek(1024)
                angles = np.frombuffer(stream.read(n * 128), dtype="<f4")[::32]
            require(
                np.allclose(angles, exported, atol=PRECISION, rtol=0),
                "wrong signed tilt or section order in exported stack",
            )


def _ledger(folder: Path, stem: str, inputs: Inputs) -> tuple[Literal[0, 1], Sha]:
    raw = (folder / f"{stem}_TLT.txt").read_bytes()
    rows = [
        _numbers(line, 3, "tilt ledger")
        for line in raw.decode("ascii").splitlines()
        if line.strip()
    ]
    require(len(rows) == len(inputs.sections), "incomplete staged tilt ledger")
    base: Literal[0, 1] = 0 if any(rec[1] == 0 for rec in rows) else 1
    for (tilt, rank, dose), v, expected in zip(
        rows, inputs.sections, inputs.ranks(base), strict=True
    ):
        require(
            rank == expected
            and abs(tilt - v.angle_deg) <= PRECISION
            and abs(dose - v.dose_e_A2) <= PRECISION,
            "tilt, acquisition order or dose disagrees with staged section",
        )
    return base, hashlib.sha256(raw).hexdigest()


def _model(path: Path, inputs: Inputs, base: Literal[0, 1], tlt_digest: Sha) -> Model:
    raw = path.read_bytes()
    lines = [s.strip() for s in raw.decode("ascii").splitlines() if s.strip()]
    require(
        lines and lines[0].startswith("# AreTomo Alignment"),
        "expected native AreTomo3 ALN",
    )
    tags: dict[str, str] = {}
    dark: list[Dark] = []
    data: list[str] = []
    local: list[str] = []
    global_header = local_header = False
    for line in lines[1:]:
        if not line.startswith("#"):
            require(global_header, "missing SEC header")
            (local if local_header else data).append(line)
        elif line == "# Local Alignment":
            require(
                global_header and not local_header, "unexpected local alignment header"
            )
            local_header = True
        elif line.split() == "# SEC ROT GMAG TX TY SMEAN SFIT SCALE BASE TILT".split():
            require(not global_header, "repeated SEC header")
            global_header = True
        else:
            key, _, value = line[1:].partition("=")
            key = key.strip()
            require(
                not global_header and key not in tags, "invalid or duplicate ALN header"
            )
            if key == "DarkFrame":
                parts = value.split()
                require(len(parts) == 3, "incomplete dark frame")
                dark.append(
                    Dark(
                        index=int(parts[0]),
                        sec=int(parts[1]),
                        angle_deg=float(parts[2]),
                    )
                )
            else:
                tags[key] = value
    require(
        set(tags)
        == {"RawSize", "NumPatches", "AlphaOffset", "BetaOffset", "Thickness"},
        "incomplete or unknown ALN header",
    )
    n = len(inputs.sections)
    require(
        tuple(map(int, tags["RawSize"].split())) == (*inputs.xy, n)
        and len(data) + len(dark) == n,
        "ALN shape or global row count differs from raw stack",
    )
    h = int(tags["NumPatches"])
    require(
        h >= 0 and local_header == (h > 0) and len(local) == h * len(data),
        "ALN local table must cover every retained view and patch",
    )
    patches: dict[tuple[int, int], Patch] = {}
    for line in local:
        t, p, cx, cy, dx, dy, valid = _numbers(line, 7, "ALN local table")
        require(
            t.is_integer()
            and p.is_integer()
            and 0 <= t < len(data)
            and 0 <= p < h
            and (int(t), int(p)) not in patches,
            "duplicate or invalid local record index",
        )
        patches[int(t), int(p)] = Patch(
            index=int(p), center_px=(cx, cy), shift_px=(dx, dy), good=valid
        )
    ranks = inputs.ranks(base)
    rows = []
    for k, line in enumerate(data):
        sec, axis, mag, tx, ty, mean, fit, scale, offset, angle = _numbers(
            line, 10, "ALN global table"
        )
        require(
            sec.is_integer()
            and 1 <= sec <= n
            and (mag, mean, fit, scale, offset) == (1, 1, 1, 1, 0),
            "invalid SEC or unsupported nonrigid global coefficients",
        )
        rows.append(
            View(
                compact=k,
                sec=int(sec),
                rank=ranks[int(sec) - 1],
                angle_deg=angle,
                axis_deg=axis,
                shift_px=(tx, ty),
                patches=tuple(patches[k, p] for p in range(h)),
            )
        )
    gauge, condition = _gauge(tuple(rows))
    return Model(
        inputs=inputs,
        aln_sha256=hashlib.sha256(raw).hexdigest(),
        rank_base=base,
        tlt_sha256=tlt_digest,
        rows=tuple(rows),
        dark=tuple(dark),
        num_patches=h,
        alpha_deg=float(tags["AlphaOffset"]),
        beta_deg=float(tags["BetaOffset"]),
        thickness_px=int(tags["Thickness"]),
        gauge_px=gauge,
        condition=condition,
    )


def _sart(model: Model, limits: Pair | None, *, fresh: bool) -> tuple[int, ...]:
    if limits is None:
        return ()
    require(limits[0] < limits[1], "invalid SART reconstruction range")
    # GetFrameIdxFromTilt uses float32 and the first row on a tie. Fresh
    # uncorrected fits use original tilt precision. CLoadAlignFile reads
    # the two-decimal ALN value instead when reloading the saved fit.
    angles = np.asarray(
        [
            model.inputs.sections[r.sec - 1].angle_deg
            if fresh and model.alpha_deg == 0
            else r.angle_deg
            for r in model.rows
        ],
        dtype=np.float32,
    )
    start, end = (int(np.argmin(np.abs(angles - np.float32(v)))) for v in limits)
    return model.secs[start : end + 1] if end > start else ()


def _echo(text: str, field: str, count: int) -> tuple[float, ...]:
    found = re.findall(r"^-" + field + r"[ \t]+([^\r\n]*)", text, re.M)
    require(len(found) == 1, f"missing or ambiguous native {field} setting")
    return _numbers(found[0], count, field)


def _log(out: Path, suffix: str, expected: bool) -> Path | None:
    # The stack worker may use an unrelated or non-UTF8 prefix. Discover by
    # suffix in this single-series directory and verify the actual rows.
    matches = [f for f in out.glob("*_Log/*" + suffix) if f.stat().st_size]
    require(
        len(matches) == int(expected), f"missing or unexpected trajectory log {suffix}"
    )
    return matches[0] if matches else None


def _bad(model: Model, limit: float) -> float:
    count = bad = 0
    for row in model.rows:
        if abs(row.angle_deg) <= limit:
            count += len(row.patches)
            bad += sum(p.good <= 0.1 for p in row.patches)
    return bad / count if count else 0.0


def _trajectory(
    folder: Path, model: Model, base: Literal[0, 1]
) -> tuple[tuple[Observation, ...], str, str | None]:
    out = folder / "out"
    gl = _log(out, "_AT_GL.csv", True)
    assert gl is not None
    lt = _log(out, "_AT_LT.csv", model.num_patches > 0)
    entries = _table(gl, 8)
    require(len(entries) == len(model.rows), "incomplete global trajectory")
    result = []
    for row, (t, rank, angle, pitch, dose, axis, x, y) in zip(
        model.rows, entries, strict=True
    ):
        v = model.inputs.sections[row.sec - 1]
        require(
            t == row.compact
            and rank == row.rank - model.rank_base + base
            and abs(angle - v.angle_deg) <= PRECISION
            and abs(pitch - model.inputs.pitch_A) <= PRECISION
            and abs(dose - v.dose_e_A2) <= PRECISION
            and abs(axis - row.axis_deg) <= 0.0051
            and max(abs(x - row.shift_px[0]), abs(y - row.shift_px[1])) <= 0.00551,
            "global trajectory disagrees with the section or ALN",
        )
        valid = [p for p in row.patches if p.good >= 0.9]
        rms = (
            math.sqrt(
                sum(dx * dx + dy * dy for dx, dy in (p.shift_px for p in valid))
                / len(valid)
            )
            if valid
            else None
        )
        result.append(
            Observation(
                compact=row.compact,
                rank=int(rank),
                angle_deg=angle,
                pitch_A=pitch,
                dose_e_A2=dose,
                axis_deg=axis,
                shift_px=(x, y),
                reliable_patches=len(valid),
                local_rms_px=rms,
            )
        )
    if lt:
        require(
            lt.parent == gl.parent,
            "local and global trajectories have different origins",
        )
        patch_log = _table(lt, 10)
        require(
            len(patch_log) == len(model.rows) * model.num_patches,
            "incomplete local trajectory",
        )
        for k, values in enumerate(patch_log):
            i, j = divmod(k, model.num_patches)
            obs = result[i]
            patch = model.rows[i].patches[j]
            require(
                values
                == (
                    i,
                    j,
                    obs.rank,
                    obs.angle_deg,
                    obs.pitch_A,
                    *patch.center_px,
                    *patch.shift_px,
                    patch.good,
                ),
                "local trajectory disagrees with the measured patch or section",
            )
    return (
        tuple(result),
        os.fsencode(gl.relative_to(folder)).hex(),
        os.fsencode(lt.relative_to(folder)).hex() if lt else None,
    )


def _matches(
    stdout: str, model: Model
) -> tuple[tuple[tuple[Match, ...], ...], tuple[int | None, ...]]:
    sections = stdout.split("# Projection matching measurements")
    require(len(sections) > 1, "missing projection matching evidence")
    passes = []
    patches = []
    patch_count = 0
    for before, section in zip(sections[:-1], sections[1:], strict=True):
        patch_count += before.count("Align patch at (")
        patches.append(patch_count - 1 if patch_count else None)
        lines = section.strip().splitlines()
        require(
            lines and lines[0].split() == "# tilt angle x shift y shift".split(),
            "malformed projection matching header",
        )
        values = []
        for line in lines[1:]:
            if not line.strip():
                break
            values.append(_numbers(line, 3, "projection matching"))
        require(
            len(values) == len(model.rows) - 1, "incomplete projection matching pass"
        )
        # The reference is the nearest-to-zero row. Printed ties can straddle zero.
        minimum = min(abs(row.angle_deg) for row in model.rows)
        matches = []
        for k, row in enumerate(model.rows):
            if abs(row.angle_deg) > minimum + 2 * PRECISION:
                continue
            order = [
                i
                for delta in range(1, len(model.rows))
                for i in (k + delta, k - delta)
                if 0 <= i < len(model.rows)
            ]
            if all(
                model.rows[i].angle_deg == v[0]
                for i, v in zip(order, values, strict=True)
            ):
                matches.append(
                    tuple(
                        Match(compact=i, angle_deg=v[0], shift_px=(v[1], v[2]))
                        for i, v in zip(order, values, strict=True)
                    )
                )
        require(
            len(matches) == 1,
            "projection matching pass does not identify the retained rows",
        )
        passes.append(matches[0])
    return tuple(passes), tuple(patches)


def _quality(folder: Path, stem: str, model: Model, stdout: str) -> QC:
    base = model.rank_base
    if _echo(stdout, "Cmd", 1) == (0,):
        # CReadMdoc uses ZValue. CTsPackage adds one only on writing the TLT.
        text = (folder / f"input/{stem}.mdoc").read_text(errors="replace")
        z = sorted(
            int(v) for v in re.findall(r"^\s*\[ZValue\s*=\s*(\d+)\s*\]", text, re.M)
        )
        base = 0 if z and z[0] == 0 else 1
        require(
            z == list(range(base, base + len(model.inputs.sections))),
            "MDOC rank sequence",
        )
    observations, gl, lt = _trajectory(folder, model, base)
    metrics = (folder / "out/TiltSeries_Metrics.csv").read_text("ascii").splitlines()
    require(
        len(metrics) == 2
        and metrics[0].startswith(
            "Tilt_Series,Thickness(Pix),Tilt_Axis,Global_Shift(Pix),Bad_Patch_Low,Bad_Patch_All,"
        )
        and metrics[0].split(",")[11:12] == ["Pix_Size(A)"],
        "missing single-series fit metrics",
    )
    series, _, data = metrics[1].partition(",")
    values = _numbers(data.replace(",", " "), 15, "fit metrics")
    thickness, axis, maximum, low, all_bad = values[:5]
    peak = max(math.hypot(*row.shift_px) for row in model.rows)
    require(
        series == stem + ".mrc"
        and thickness == model.thickness_px
        and abs(axis - model.rows[0].axis_deg) <= 0.0051
        and abs(maximum - peak) <= 0.006
        and abs(low - _bad(model, 30.9)) <= PRECISION
        and abs(all_bad - _bad(model, 90)) <= PRECISION
        and abs(values[10] - model.inputs.pitch_A) <= PRECISION,
        "native metrics disagree with the fit or calibrated detector",
    )
    requested_axis, search = _echo(stdout, "TiltAxis", 2)
    if search < 0 and requested_axis != 0:
        require(
            abs(requested_axis - model.inputs.axis_deg) <= PRECISION
            and all(
                abs(row.axis_deg - model.inputs.axis_deg) <= 0.011 for row in model.rows
            ),
            "native worker changed the fixed signed tilt axis",
        )
    requested = int(math.prod(_echo(stdout, "AtPatch", 2)))
    targets = tuple(
        (int(x), int(y))
        for x, y in re.findall(r"Align patch at \(\s*(-?\d+),\s*(-?\d+)\)", stdout)
    )
    require(
        len(targets) == model.num_patches
        and requested >= model.num_patches
        and (requested >= 4) == (model.num_patches > 0)
        and ("Fit local motion." in stdout) == bool(model.num_patches),
        "requested local fit or measured patch population differs from ALN",
    )
    scores = tuple(
        AxisScore(candidate_line=int(i), score=float(s))
        for i, s in re.findall(r"Best tilt axis:\s*(\d+), Score:\s*(\S+)", stdout)
    )
    passes, patches = _matches(stdout, model)
    refinements = tuple(
        Refinement(axis_deg=float(a), max_delta_z_px=float(z))
        for a, z in re.findall(
            r"^Refine tilt aixs and z:\s*(\S+)\s+(\S+)", stdout, re.M
        )
    )
    require(
        bool(refinements) == bool(model.num_patches)
        and (
            not refinements
            or abs(refinements[-1].axis_deg - model.rows[0].axis_deg) <= 0.0051
        ),
        "local refinement trace differs from fit",
    )
    errors = tuple(float(x) for x in re.findall(r"^Error:\s*(\S+)", stdout, re.M))
    edges = re.findall(r"Sample edges:\s*(-?\d+)\s+(-?\d+)", stdout)
    profile = folder / f"tmp/{stem}_Thick_CC.csv"
    cc = []
    if profile.is_file():
        for i, line in enumerate(profile.read_text("ascii").splitlines()):
            index, value, _, _ = _numbers(line.replace(",", " "), 4, profile.name)
            require(index == i, "invalid thickness profile index")
            cc.append(value)
    return QC(
        rank_base=base,
        global_path_hex=gl,
        local_path_hex=lt,
        observations=observations,
        maximum_shift_px=maximum,
        bad_low_fraction=low,
        bad_all_fraction=all_bad,
        prealignment_errors_px=errors,
        projection_passes=passes,
        projection_patches=patches,
        refinements=refinements,
        axis_scores=scores,
        patch_targets_px=targets,
        patch_count_requested=requested,
        reported_edges_px=(int(edges[0][0]), int(edges[0][1])) if edges else None,
        thickness_cc=tuple(cc),
    )


def _export(out: Path, stem: str, model: Model, mode: int) -> Export:
    directory = out / (stem + "_Imod")
    prefix = stem + "_st"
    n = len(model.inputs.sections)
    secs = tuple(range(1, n + 1)) if mode == 1 else model.secs
    actual = _table(directory / (prefix + ".xf"), 6)
    angles = _table(directory / (prefix + ".tlt"), 1)
    xtilt = _table(directory / (prefix + ".xtilt"), 1)
    require(
        len(actual) == len(angles) == len(xtilt) == len(secs),
        "wrong IMOD export section count",
    )
    by_sec = {v.sec: v.angle_deg for v in (*model.rows, *model.dark)}
    dm = dt = 0.0
    for sec, xf, angle, xt in zip(secs, actual, angles, xtilt, strict=True):
        if mode == 3 or sec in model.excluded_secs:
            expected = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        else:
            transform = model.view(sec).transform
            expected = (*transform.matrix, *transform.shift_px)
        delta = [abs(a - b) for a, b in zip(xf, expected, strict=True)]
        dm = max(dm, *delta[:4])
        dt = max(dt, *delta[4:])
        require(
            angle == (by_sec[sec],) and xt == (0.0,),
            "wrong signed export tilt or section order",
        )
    require(
        dm <= 0.0006 and dt <= 0.007, "exported XF differs from the native alignment"
    )
    name = stem if mode == 1 else prefix
    csv = (directory / (name + "_order_list.csv")).read_text("ascii").splitlines()
    require(
        len(csv) == len(secs) + 1 and csv[0].strip() == "ImageNumber, TiltAngle",
        "invalid exported acquisition list",
    )
    order = tuple(sorted(secs, key=lambda s: model.inputs.sections[s - 1].acquisition))
    table = [
        _numbers(line.replace(",", " "), 2, "export acquisition list")
        for line in csv[1:]
    ]
    require(
        all(
            v == (i, by_sec[s])
            for i, (v, s) in enumerate(zip(table, order, strict=True), 1)
        ),
        "export lost acquisition ranks or assigned angles to the wrong sections",
    )
    mrc = directory / (prefix + ".mrc")
    if mode == 1:
        require(not mrc.exists(), "unexpected raw partner in mode 1 export")
    else:
        xy = model.aligned_xy if mode == 3 else model.inputs.xy
        _stack(
            mrc,
            xy,
            len(secs),
            model.inputs.pitch_A,
            exported=tuple(by_sec[sec] for sec in secs),
        )
    newstack = (directory / "newst.com").read_text("ascii")
    for key, filename in (
        ("InputFile", name + ".mrc"),
        ("OutputFile", prefix + ".ali"),
        ("TransformFile", prefix + ".xf"),
    ):
        require(
            re.findall(r"^" + key + r"[ \t]+(\S+)[ \t]*$", newstack, re.M)
            == [filename],
            "wrong input, output or transform in native newst.com",
        )
    tilt = (directory / "tilt.com").read_text("ascii")
    exclusions = re.findall(r"^EXCLUDELIST\s+(\S+)", tilt, re.M)
    expected_excluded = model.excluded_secs if mode == 1 else ()
    require(
        len(exclusions) == int(bool(expected_excluded))
        and (
            not exclusions
            or tuple(map(int, exclusions[0].split(","))) == expected_excluded
        ),
        "IMOD command excludes different sections",
    )
    return Export(
        mode=mode,
        detector_source="original"
        if mode == 1
        else "preprocessed"
        if mode == 2
        else "aligned",
        local_applied=mode == 3 and model.num_patches > 0,
        newstack_input=name + ".mrc",
        newstack_output=prefix + ".ali",
        newstack_transform=prefix + ".xf",
        secs=secs,
        order_secs=order,
        order_ranks=tuple(int(v[0]) for v in table),
        order_angles_deg=tuple(v[1] for v in table),
        order_consistent=True,
        max_matrix_error=dm,
        max_shift_error_px=dt,
    )


def _dark_log(stdout: str, model: Model) -> None:
    groups = re.findall(
        r"removed dark frames of series (\d+)[ \t]*\n((?:Remove image [^\n]*\n)*)",
        stdout.replace("\r\n", "\n"),
    )
    require(groups and groups[0][0] == "0", "missing native selection record")
    expected = sorted(
        (d.index, model.inputs.sections[d.sec - 1].angle_deg) for d in model.dark
    )
    for _, text in groups:
        rows = sorted(
            (int(i), float(angle))
            for i, angle in re.findall(r"Remove image (\d+) at\s+(\S+) deg", text)
        )
        require(
            len(rows) == len(expected)
            and all(
                i == j and abs(angle - tilt) <= PRECISION
                for (i, angle), (j, tilt) in zip(rows, expected, strict=True)
            ),
            "automatic dark selection disagrees with the alignment",
        )


def _rotation(before: Model, after: Model) -> None:
    angle = before.rows[0].axis_deg - 180
    if angle < -180:
        angle += 360
    require(
        before.secs == after.secs
        and before.dark == after.dark
        and before.alpha_deg == after.alpha_deg
        and before.beta_deg == after.beta_deg
        and before.thickness_px == after.thickness_px,
        "axis rotation changed the underlying fit",
    )
    for old, new in zip(before.rows, after.rows, strict=True):
        require(
            abs(new.axis_deg - angle) <= 0.00011
            and old.angle_deg == new.angle_deg
            and old.shift_px == new.shift_px
            and old.patches == new.patches,
            "rotation did not preserve the signed translations and local coefficients",
        )


def read(
    folder: Path,
    inputs: Inputs,
    *,
    stem: str,
    stdout: str,
    cmd: int,
    out_imod: int,
    prior: Report | None = None,
    recon_range: Pair | None = None,
) -> Report:
    """Read one run with the expected original section ledger and command.

    Cmd 0 consumes the freshly summed stack in out/. Cmd 1 fits input/.
    Commands 2–4 load the exact prior ALN from input/ with the original partners.
    """
    require(
        stem not in ("", ".", "..") and Path(stem).name == stem,
        "invalid native series stem",
    )
    require(
        cmd in (0, 1, 2, 3, 4) and out_imod in (0, 1, 2, 3),
        "unknown AreTomo3 command or export",
    )
    require(_echo(stdout, "Cmd", 1) == (cmd,), "unexpected AreTomo3 command")
    out = folder / "out"
    source = out if cmd == 0 else folder / "input"
    _stack(source / f"{stem}.mrc", inputs.xy, len(inputs.sections), inputs.pitch_A)
    base, digest = _ledger(source, stem, inputs)
    fresh = out / f"{stem}.aln"
    qc = None
    if cmd in (0, 1):
        require(prior is None, "a new fit cannot be labeled as a reloaded model")
        model = _model(fresh, inputs, base, digest)
        qc = _quality(folder, stem, model, stdout)
    else:
        if prior is None:
            raise ValueError(
                "reconstruction, optics or rotation requires the original fit"
            )
        require(
            prior.model.inputs == inputs
            and prior.model.tlt_sha256 == digest
            and hashlib.sha256((source / f"{stem}.aln").read_bytes()).hexdigest()
            == prior.model.aln_sha256,
            "reloaded alignment or staged sections changed",
        )
        _log(out, "_AT_GL.csv", False)
        _log(out, "_AT_LT.csv", False)
        require(
            not any(
                k in stdout
                for k in (
                    "Projection matching measurements",
                    "Pre-align tilt series",
                    "Fit local motion.",
                    "Align patch at (",
                )
            )
            and not (out / "TiltSeries_Metrics.csv").is_file(),
            "reconstruction or rotation performed a new fit",
        )
        if cmd == 4:
            model = _model(fresh, inputs, base, digest)
            _rotation(prior.model, model)
        else:
            require(not fresh.exists(), "unexpected new ALN during model reuse")
            model = prior.model
    if cmd != 3:
        _dark_log(stdout, model)
    export = None
    if cmd in (0, 1, 4) and out_imod:
        export = _export(out, stem, model, out_imod)
    if cmd in (0, 1):
        require(
            _echo(stdout, "OutImod", 1) == (out_imod,),
            "IMOD export differs from the request",
        )
    selected: tuple[int, ...]
    updates: tuple[int, ...] = ()
    primary: Literal["WBP", "SART"] | None
    if cmd == 3:
        limits = None
        selected = ()
        primary = None
    else:
        lo, hi = _echo(stdout, "ReconRange", 2)
        limits = recon_range if recon_range is not None else (lo, hi)
        require(
            abs(limits[0] - lo) <= PRECISION and abs(limits[1] - hi) <= PRECISION,
            "reconstruction range differs from the request",
        )
        primary = "WBP" if _echo(stdout, "Wbp", 1)[0] == 1 else "SART"
        # CTomoSart::DoIt lines 64–85 weights and backprojects every
        # retained view before applying the range to iterative updates.
        selected = model.secs
        if primary == "SART" or "start SART reconstruction..." in stdout:
            updates = _sart(model, limits, fresh=cmd in (0, 1))
            require(updates, "empty SART reconstruction selection")
    return Report(
        cmd=cmd,
        operation=("fit", "fit", "reuse", "optics", "rotate")[cmd],
        model=model,
        qc=qc,
        export=export,
        primary=primary,
        recon_range=limits,
        selection_secs=selected,
        initial_backprojection_secs=selected,
        sart_secs=updates,
    )
