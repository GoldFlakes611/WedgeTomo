"""Closed global Warp profiles shared by preview, launch and portable readback."""

import math
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from . import cuda_events, image_steps, profiles, projections, warp_driver
from . import science as s
from .geometry import require
from .storage import Record

if TYPE_CHECKING:
    from .checks import Conversion

MOTION = "warp.motion"
CTF = "warp.ctf"


@dataclass(frozen=True)
class Run:
    mode: str
    xy: tuple[int, int]
    pitch: float
    views: tuple[s.Exposure, ...]
    dose: float = 0.0
    phase: bool = False
    amplitude: float = 0.07
    defocus_max: int = 5
    window: int = 512

    @property
    def profile(self) -> str:
        return CTF if self.mode == "ctf" else MOTION

    @property
    def folder(self) -> str:
        return "warp-" + self.mode

    @property
    def archive(self) -> str:
        return self.folder + ".zip"

    @property
    def step(self) -> int:
        return 2 if self.mode == "dose" else 1

    @property
    def frame_counts(self) -> tuple[int, ...]:
        return tuple(
            v.frames.count if self.profile == MOTION and v.frames else 1
            for v in self.views
        )

    @property
    def exposure(self) -> str:
        return str(self.dose) if self.dose else "0"

    @property
    def native(self) -> tuple[str, ...]:
        return (self.archive, *cuda_events.artifacts(self.profile, self.step))

    @property
    def images(self) -> tuple[str, ...]:
        if self.profile == CTF:
            return ()
        role = "weighted" if self.dose else "sum"
        return tuple(f"warp-{role}-{i:04}.mrc" for i in range(len(self.views)))

    def command(self) -> list[str]:
        launcher = profiles.resolve(profiles.WARP[0])
        worker = profiles.resolve(profiles.WARP[2])
        require(launcher and worker, "missing Warp installation")
        return [
            sys.executable,
            "-I",
            str(Path(warp_driver.__file__).resolve()),
            str(launcher),
            str(worker),
            self.mode,
            str(len(self.views)),
            str(self.pitch),
            self.exposure,
            str(int(self.phase)),
            str(self.amplitude),
            str(self.defocus_max),
            str(self.window),
        ]

    def portable(self) -> tuple[s.Command, ...]:
        settings, manager = warp_driver.commands(
            self.mode,
            str(self.pitch),
            self.exposure,
            self.phase,
            str(self.amplitude),
            str(self.defocus_max),
            str(self.window),
        )
        return (
            s.Command(program="WarpTools", arguments=tuple(settings)),
            s.Command(program="WarpTools", arguments=tuple(manager)),
            s.Command(
                program="WarpWorker2",
                arguments=("-d", "0", "-q", "proc/tasks", "--log-dir", "proc/logs"),
            ),
        )


def runs(
    m: s.Member, profile: str, params: Record, *, stored: bool = False
) -> tuple[Run, ...]:
    frame = m.frame
    if not frame:
        raise ValueError("missing Warp input grid")
    pitch = frame.angpix
    xy = frame.xy
    require(
        all(512 <= n <= 4096 and n % 2 == 0 for n in xy)
        and 0.5 <= pitch <= 4.5
        and 1 <= len(m.views) <= 256,
        "Warp requires 1–256 calibrated exposures on an even 512–4096 pixel grid at 0.5–4.5 Å per pixel",
    )
    if profile == CTF:
        window = params.get("window_px", 512)
        # ProcessCTF extracts DimsRegionLarge = 2 * Window. An incomplete
        # region can leave no FFT batches at all on a small detector.
        require(
            window == 512
            and (stored or min(xy) >= 1024)
            or window == 256
            and xy == (512, 512)
            and pitch in (2.0, 4.0)
            and params["amplitude_contrast"] == 0.07
            and not params["fit_phase"]
            and params["defocus_max_um"] == 5,
            "512-pixel CTF fits need both sides at least 1024. Use window_px 256 for a 512-square detector at 2 or 4 Å, contrast 0.07, fixed zero phase and 5 µm search limit.",
        )
        views = (
            tuple(v for v in m.views if v.focus is not None)
            if stored
            else projections.view_order(m)
        )
        require(
            (stored or m.stage == "views" and not any(v.focus for v in m.views))
            and views
            and all(v.image and v.plane_sha256 and v.dose_e_A2 for v in views)
            and all(
                m.resources()[v.image].branch == "unweighted" for v in views if v.image
            )
            and m.optics.amplitude_contrast == params["amplitude_contrast"]
            and m.optics.amplitude_contrast in (0.07, 0.10)
            and params["defocus_max_um"] in (5, 8)
            and all(
                getattr(m.optics, field) == params[field] == value
                for field, value in (
                    ("voltage_kV", 300.0),
                    ("cs_mm", 2.7),
                )
            ),
            "CTF requires separate, untreated unweighted projections with dose, 300 kV, Cs 2.7 mm and amplitude contrast 0.07 or 0.10",
        )
        return (
            Run(
                "ctf",
                xy,
                pitch,
                views,
                phase=params["fit_phase"],
                amplitude=params["amplitude_contrast"],
                defocus_max=params["defocus_max_um"],
                window=window,
            ),
        )

    acq = m.acquisition
    if not isinstance(acq, s.MovieAcquisition) or not m.gain:
        raise ValueError("motion requires calibrated MRC or TIFF intake movies")
    require(
        profile == MOTION
        and (stored or m.stage == "movies" and not m.history)
        and params["gain"] == "declared"
        and params["binning"] == 1
        and frame.xy == acq.detector_xy
        and pitch == acq.sampling.angpix
        and acq.binning == 1
        and acq.oriented_gain_sha256
        and all(
            v.frames
            and 3 <= v.frames.count <= 32
            and v.frames.groups == v.frames.count
            and math.prod(xy) * v.frames.count <= 150_000_000
            for v in m.views
        ),
        "motion requires original unbinned frames, verified gain and 3–32 frames within the native memory budget",
    )
    unweighted = Run("motion", xy, pitch, m.views)
    if not params["dose_weight"]:
        return (unweighted,)
    dose = m.views[0].dose_e_A2
    if not dose or not all(
        v.dose_e_A2 == dose
        and v.frames
        and (
            v.frames.uniform_e_A2 is not None
            or v.frames.dose_e_A2
            and len(set(v.frames.dose_e_A2)) == 1
        )
        for v in m.views
    ):
        raise ValueError(
            "per-movie weighting requires equal positive movie doses with uniform frame exposure"
        )
    return (unweighted, Run("dose", xy, pitch, m.views, dose=dose))


def workspace_bytes(tasks: tuple[Run, ...]) -> int:
    """Allowance for a single calibrated input plus retained products and publication."""
    first = tasks[0]
    pixels = math.prod(first.xy)
    # Raw frames are disposable only after independent post-run readback.
    staged = sum(1024 + 4 * pixels * n for n in first.frame_counts)
    # Motion writes full and two parity stacks in half precision. Preserve the
    # archive, portable view and publication copies. Reserve queue/log overhead.
    output = sum(
        (32 * pixels if run.profile == MOTION else 2 << 20) * len(run.views)
        + (8 << 20) * (1 + len(run.views))
        for run in tasks
    )
    profile = profiles.get(first.profile)
    return staged + output + ((2 * profile.memory_mib + 1024) << 20)


def check_workspace(root: Path, tasks: tuple[Run, ...]) -> int:
    amount = workspace_bytes(tasks)
    require(
        shutil.disk_usage(root).free >= amount,
        f"Warp staging and publication require {math.ceil(amount / 2**20)} MiB free",
    )
    return amount


def assess(test: "Conversion", root: Path, params: Record, ready: bool) -> None:
    if not ready:
        return
    m = test.member
    try:
        tasks = runs(m, test.profile.key, params)
        workspace = check_workspace(root, tasks)
        if tasks[0].profile == MOTION:
            image_steps.available(root, m, image_steps.INTEGRATE, params)
        else:
            for v in tasks[0].views:
                projections.image(root, m, v)
    except (OSError, ValueError) as exc:
        test.add(
            "WARP_INPUT",
            "unsupported",
            "pixels",
            str(exc)[:500],
            "Select the original calibrated movies or separate unweighted projections for this profile.",
        )
        return
    test.add(
        "WARP_INPUT",
        "fully-supported",
        "pixels",
        "The detector, exposure ledger and correction history match the Warp operation.",
        "Preserve original frames and the unweighted branch.",
        values={
            "tasks": [run.mode for run in tasks],
            "views": [v.id for v in tasks[0].views],
            "frame_counts": list(tasks[0].frame_counts),
            "pixel_A": tasks[0].pitch,
            "workspace_bytes": workspace,
        },
    )


def builds() -> tuple[s.Build, ...]:
    launch, manager, worker = profiles.WARP
    version = profiles.WARP_RELEASE
    return (
        s.Build(
            name="WarpTools",
            version=version,
            sha256=manager.sha256,
            launcher_sha256=launch.sha256,
        ),
        s.Build(name="WarpWorker2", version=version, sha256=worker.sha256),
        *(
            s.Build(name=name, version=version, sha256=sha)
            for name, sha in profiles.WARP_LIBRARIES.items()
        ),
        s.Build(name="wedge-trace", version="1", sha256=profiles.PROFILER),
        s.Build(name="cupti", version="12", sha256=profiles.CUPTI),
    )


def settings(tasks: tuple[Run, ...]) -> tuple[s.Setting, ...]:
    return (
        s.Setting(name="logical_device", value=0),
        s.Setting(name="runs", value=tuple(run.mode for run in tasks)),
        s.Setting(name="native_frame_counts", value=tasks[0].frame_counts),
        s.Setting(name="native_input_ids", value=tuple(v.id for v in tasks[0].views)),
        s.Setting(
            name="native_exposures", value=tuple(float(run.exposure) for run in tasks)
        ),
        s.Setting(name="native_pixel_A", value=tasks[0].pitch, unit="Å/px"),
    )


def trace(execution: s.Execution, tasks: tuple[Run, ...]) -> s.Execution:
    from . import image_products

    traced = image_products.replace_execution(execution, (*execution.builds, *builds()))
    return s.Execution.model_validate(
        {
            **traced.model_dump(),
            "producer": "WarpWorker2",
            "commands": tuple(command for run in tasks for command in run.portable()),
            "effective": (*traced.effective, *settings(tasks)),
        }
    )


def history(m: s.Member, tasks: tuple[Run, ...]) -> tuple[s.Treatment, ...]:
    run = tasks[0]
    if run.profile == CTF:
        return (
            s.Treatment(
                operation="ctf",
                state="estimated",
                model="Warp global per-view CTF",
                evidence=run.archive,
                settings=(
                    s.Setting(name="fit_phase", value=run.phase),
                    s.Setting(name="defocus_max_um", value=run.defocus_max, unit="µm"),
                    s.Setting(name="amplitude_contrast", value=run.amplitude),
                    *(
                        (s.Setting(name="window_px", value=256, unit="px"),)
                        if run.window == 256
                        else ()
                    ),
                ),
            ),
        )
    if not m.gain:
        raise ValueError("no gain declared for Warp")
    treatments = [
        s.Treatment(
            operation="gain",
            state="applied",
            model=m.gain.operation,
            evidence=m.gain.asset,
        ),
        s.Treatment(
            operation="motion",
            state="applied",
            model="Warp global trajectory",
            evidence=run.archive,
            settings=(s.Setting(name="grid_xyz", value=(1, 1, 3)),),
        ),
        s.Treatment(
            operation="integrate",
            state="applied",
            model="Warp motion-corrected sum",
            evidence=run.archive,
            settings=(s.Setting(name="divide_native_by_frame_count", value=True),),
        ),
    ]
    if len(tasks) == 2:
        dose = tasks[1]
        treatments.append(
            s.Treatment(
                operation="dose",
                state="applied",
                model="Warp per-movie exposure",
                evidence=dose.archive,
                branch="weighted",
                settings=(
                    s.Setting(name="movie_dose", value=dose.dose, unit="e/Å²"),
                    s.Setting(name="prior_movies", value=False),
                ),
            )
        )
    return tuple(treatments)
