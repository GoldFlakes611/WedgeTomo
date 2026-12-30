"""Logical growth for local scientific processing, separate from its eligibility."""

import math
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from . import capacity, native_profiles, profiles
from .capacity import MIB
from .geometry import require
from .measured import Record
from .science import Member, MovieAcquisition
from .storage import Record as Document

# Per job, including stdout, stderr and WedgeTomo's own messages.
LOG = 16 * MIB


class Space(Record):
    format: Literal["wedge.science-space/1"] = "wedge.science-space/1"
    estimate: Literal[True] = True
    filesystem: Literal["project"] = "project"
    shared_bytes: int
    retained_asset_bytes: int
    browsing_asset_bytes: int
    peak_scratch_bytes: int
    metadata_allowance_bytes: int
    log_limit_bytes: int
    peak_growth_bytes: int
    reserve_bytes: int
    concurrent_reservation_bytes: int
    shortfall_bytes: int
    working_bytes: int
    memory_reserve_bytes: int
    alternative: str = "Run fewer eligible series or restore to a larger filesystem. Keep original files and managed objects."


@dataclass(frozen=True)
class Cost:
    retained: int
    scratch: int
    overhead: int
    memory: int

    @property
    def growth(self) -> int:
        # The private output becomes the managed result by rename. The
        # researcher gets one separate editable view after publication.
        return 2 * self.retained + self.scratch + self.overhead

    def plan(self) -> Document:
        return {
            "growth": self.growth,
            "working": self.memory,
            "reserve": capacity.reserve_bytes(),
            "memory_floor": capacity.memory_reserve_bytes(),
        }


def monitor(directory: Path, budget: Document, *, audit: bool) -> None:
    """Check actual headroom between writes and the size of this private tree."""
    capacity.check_space(
        directory, budget["reserve"] + min(budget["growth"] // 2, capacity.CHECK_BYTES)
    )
    available, pressure = capacity.memory()
    require(
        available >= budget["memory_floor"] and pressure < 1,
        "insufficient processing memory headroom or excessive memory pressure",
    )
    if audit:
        size = 0
        for p in directory.rglob("*"):
            try:
                size += p.lstat().st_size
            except FileNotFoundError:
                # The native queue moves active work to its completed directory.
                continue
        excess = size - budget["growth"]
        require(excess <= 0, f"working files exceeded disk allowance by {excess} bytes")


def metadata_cost(db: sqlite3.Connection, revisions: set[str], *, native: bool) -> int:
    # Include the next snapshot, canonical records, journal and folder reports.
    size = sum(
        r[0]
        for rid in revisions
        for r in db.execute("SELECT size FROM publications WHERE revision=?", (rid,))
    )
    return 8 * MIB + 8 * size + (4 * LOG if native else 0)


def estimate(
    db: sqlite3.Connection,
    profile: profiles.Profile,
    m: Member,
    params: Document,
    revision: str,
) -> Cost:
    """Estimate from validated grids, source sizes and qualified job layouts."""
    key = profile.key
    n = len(m.included)
    xy = m.frame.xy if m.frame else (0, 0)
    if (
        key in ("wedge.resample", "wedge.apodize", "wedge.lowpass")
        or key in profiles.TILT_KEYS
        or key == "relion.cpu"
    ):
        if not m.aligned:
            xy = next(
                (
                    v.transform.target.xy
                    for v in m.views
                    if v.transform and not v.exclusion
                ),
                xy,
            )
    pixels = math.prod(xy)
    stack = 1024 + 4 * pixels * n
    volume = 1024 + 4 * pixels * int(params.get("thickness_px", 128))
    retained = scratch = 0
    if key == "wedge.integrate" and isinstance(m.acquisition, MovieAcquisition):
        b = int(params["binning"])
        retained = len(m.views) * (
            1024 + 4 * math.prod(m.acquisition.detector_xy) // (b * b)
        )
    elif key in ("wedge.stack", "wedge.resample", "wedge.apodize", "wedge.lowpass"):
        retained = stack
    elif key in profiles.TILT_KEYS or key == "relion.cpu":
        # Aligned input, native volume and reoriented reconstruction.
        retained = stack + 2 * volume
        if key == "relion.cpu":
            scratch = max(3 * (1 << 30), volume + n * (1024 + 4 * pixels))
    elif key in native_profiles.RELION:
        from . import relion_jobs

        retained, scratch = relion_jobs.space(m, key, params)
    elif key in native_profiles.WARP:
        from . import warp_jobs

        retained, scratch = warp_jobs.space(m, key, params)
    elif key in native_profiles.ARETOMO:
        from . import aretomo_jobs

        retained, scratch = aretomo_jobs.space(m, key, params)
    elif key in native_profiles.IMOD:
        # The backend sees private inputs. Keep only its distinct products
        # and compact report. Originals stay in their existing asset roles.
        selected_sources = {m.stack}
        if key == "imod.alignframes":
            selected_sources = {
                v.frames.movie
                for v in m.views
                if v.frames and v.id == params["movie_id"]
            }
            if m.gain:
                selected_sources.add(m.gain.asset)
        sources = sum(a.size or 0 for a in m.assets if a.role in selected_sources)
        retained = 8 * MIB + LOG
        if key == "imod.bead-reconstruct":
            retained += 1024 + 4 * pixels * len(m.views) + volume
        elif key == "imod.alignframes":
            retained += 4 * (1024 + 4 * pixels)
        elif key in ("imod.ctfphaseflip", "imod.mtffilter"):
            retained += stack
        scratch = sources + retained
    elif key in profiles.GLOBAL_KEYS:
        # Native archives contain prealignment and source, or full stack,
        # parity partners and the native volume plus the portable output.
        retained = 2 * stack if key == "imod.patch" else 3 * stack + 2 * volume
        scratch = 4 * (1 << 30)
    elif key in profiles.WARP_KEYS:
        from . import warp_plan

        runs = warp_plan.runs(m, key, params)
        for run in runs:
            if run.profile == warp_plan.MOTION:
                retained += (10 * math.prod(run.xy) + 4096) * len(run.views)
            else:
                retained += (2 * run.window**2 + 1024) * len(run.views)
        scratch = warp_plan.workspace_bytes(runs)
    elif key in profiles.TILT_SERIES:
        # Each signed projection uses a private original movie and average.
        roles = {
            role
            for v in m.views
            if not v.exclusion and v.frames and v.image
            for role in (v.frames.movie, v.image)
        }
        scratch = sum(a.size or 0 for a in m.assets if a.role in roles) + (1 << 30)
        if key == "warp.reconstruct":
            retained = volume + 1024 + 2 * pixels * 128
    memory = profile.memory_mib * MIB
    if profile.hardware == profiles.GPU:
        scratch = max(scratch, 2 * memory)
    return Cost(
        retained,
        scratch,
        metadata_cost(db, {revision}, native=bool(profile.binaries)),
        memory,
    )


@dataclass
class Costs:
    """The direct batch runs serially. Each parallel worker reserves separately."""

    rows: dict[str, Cost] = field(default_factory=dict)
    shared: dict[str, int] = field(default_factory=dict)

    def add(
        self,
        db: sqlite3.Connection,
        profile: profiles.Profile,
        m: Member,
        params: Document,
        revision: str,
    ) -> None:
        self.rows[m.series] = estimate(db, profile, m, params, revision)
        for item in m.assets:
            if item.path not in self.shared:
                if item.size is None:
                    r = db.execute(
                        "SELECT size FROM artifacts WHERE path=?", (item.path,)
                    ).fetchone()
                    if r:
                        self.shared[item.path] = r[0]
                else:
                    self.shared[item.path] = item.size

    def report(self, root: Path) -> Space:
        retained = sum(r.retained for r in self.rows.values())
        scratch = max((r.scratch for r in self.rows.values()), default=0)
        # Account for collecting the finished members into a result snapshot.
        overhead = 2 * sum(r.overhead for r in self.rows.values())
        growth = retained * 2 + scratch + overhead
        reserve = capacity.reserve_bytes()
        other = capacity.disk_requirement(root, reserve) - reserve
        return Space(
            shared_bytes=sum(self.shared.values()),
            retained_asset_bytes=retained,
            browsing_asset_bytes=retained,
            peak_scratch_bytes=scratch,
            metadata_allowance_bytes=overhead,
            log_limit_bytes=LOG,
            peak_growth_bytes=growth,
            reserve_bytes=reserve,
            concurrent_reservation_bytes=other,
            shortfall_bytes=max(0, growth + reserve + other - capacity.free(root))
            if self.rows
            else 0,
            working_bytes=max((r.memory for r in self.rows.values()), default=0),
            memory_reserve_bytes=capacity.memory_reserve_bytes(),
        )
