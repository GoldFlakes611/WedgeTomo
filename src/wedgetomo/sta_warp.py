"""Isolated Warp processing with an explicit projection and correction ledger."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Literal

from pydantic import JsonValue

from . import (
    backend_settings,
    particles,
    sta_activity,
    sta_devices,
    sta_files,
    sta_jobs,
    sta_movies,
    sta_native,
    storage,
    warp_geometry,
    warp_native,
    warp_options,
)
from . import science as s
from .capacity import MIB
from .geometry import require
from .measured import Name, Positive, Record, Size
from .recipes import AnalysisRequest, Recipe

FRAME = "frame.settings"
TILT = "tilt.settings"
Field = tuple[Size, Size, Size]


class State(Record):
    format: Literal["wedge.warp-series/1"] = "wedge.warp-series/1"
    series: Name
    acquisition: sta_movies.Series
    tree: sta_files.Tree
    grid_xyz: Field
    history: tuple[Name, ...]
    quality: dict[Name, dict[str, JsonValue]] = {}
    excluded: dict[Name, Name] = {}
    # Native tomostar order and enabled flags are different from acquisition order.
    order: tuple[Name, ...] = ()
    enabled: tuple[bool, ...] = ()
    geometry: warp_geometry.Geometry | None = None
    parameters: dict[str, JsonValue] = {}
    decisions: dict[str, JsonValue] = {}
    frame: particles.Frame | None = None
    map: Name | None = None
    pitch_A: Positive | None = None
    next_operations: tuple[Name, ...]

    @property
    def tomostar(self) -> str:
        return f"tomostar/{self.series}.tomostar"

    @property
    def xml(self) -> str:
        return f"tilt/{self.series}.xml"

    def advance(
        self,
        work: sta_files.Work,
        operation: str,
        following: tuple[str, ...],
        settings: Record,
        **changes: object,
    ) -> State:
        data = self.model_dump()
        data.update(
            tree=work.tree,
            history=(*self.history, operation),
            parameters=settings.model_dump(mode="json"),
            next_operations=following,
            **changes,
        )
        return State.model_validate(data)


class Setup(Record):
    acquisition: sta_movies.Acquisition
    grid_xyz: Field
    bin_times: float = 0.0


def settings(tool: str, **options: JsonValue) -> backend_settings.Settings:
    return backend_settings.Settings(
        format="wedge.native-settings/1",
        package="WarpTools",
        build="2.0.0dev41",
        tool=tool,
        parameters=options,
    )


def environment(path: Path) -> dict[str, str]:
    env = sta_native.environment()
    env.update(
        PATH=os.pathsep.join([str(path.parent), env["PATH"]]),
        LD_LIBRARY_PATH=os.pathsep.join(
            [str(path.parent.parent / "lib"), str(path.parent), "/usr/lib/wsl/lib"]
        ),
        DOTNET_PROCESSOR_COUNT="1",
        DOTNET_ROOT=str(path.parent.parent / "lib/dotnet"),
        DOTNET_CLI_TELEMETRY_OPTOUT="1",
        DOTNET_EnableDiagnostics_IPC="0",
        DOTNET_EnableDiagnostics_Debugger="0",
        CUDA_VISIBLE_DEVICES="-1",
    )
    return env


def worker_arguments() -> dict[str, JsonValue]:
    return dict(
        device_list=[0], perdevice=1, external_provisioner=True, task_dir="tasks"
    )


def compile_call(
    spec: backend_settings.Settings,
    req: sta_devices.Request | None = None,
    count: int = 1,
) -> sta_native.Call:
    return call(warp_options.compile(spec).argv, req, count)


def call(
    arguments: tuple[str, ...], req: sta_devices.Request | None = None, count: int = 1
) -> sta_native.Call:
    program = "WarpTools"
    path, manager = sta_native.executable(program)
    env = environment(path)
    command = s.Command(program=program, arguments=arguments)
    if req is None:
        return sta_native.Call(command, [str(path), *arguments], env, (manager,))
    binary, worker = sta_native.executable("WarpWorker2")
    boards = sta_devices.inventory()
    binding = sta_devices.resolve(req, boards if req.layout else boards[:1])
    require(
        binding.devices == [0],
        "Warp processing uses one local worker on a single selected GPU",
    )
    env["CUDA_VISIBLE_DEVICES"] = binding.visible
    route = sta_activity.Route(binding, (sta_activity.target(worker.name, binary),))
    return sta_native.Call(
        command,
        [
            sys.executable,
            "-I",
            "-m",
            "wedgetomo.sta_warp_worker",
            str(path),
            str(binary),
            str(count),
            *arguments,
        ],
        env,
        (manager, worker),
        route,
    )


def finish(work: sta_files.Work) -> None:
    """Retain worker instructions, logs, actual task identifiers and exit record."""
    receipt = json.loads((work.path / "worker-complete.json").read_bytes())
    work.ctx.append((work.path / "manager.log").read_bytes()[-3000:])
    names = ["worker-complete.json", "manager.log", "worker.log"]
    names.extend(f"tasks/done/{item['id']}.json" for item in receipt["tasks"])
    names.extend(
        str(p.relative_to(work.path))
        for p in sorted((work.path / "worker-logs").glob("*.log"))
    )
    for name in names:
        work.collect(
            f"Reports/{work.revision}/{name}", "diagnostic", path=work.path / name
        )


def bind(
    work: sta_files.Work,
    state: State,
    names: list[str],
    *,
    copies: list[str] | None = None,
) -> None:
    """Mount only required dependencies. Writable XML and settings are private."""
    keys = sorted(set(names))
    private = {
        n
        for n in keys
        if n.endswith((".xml", ".star", ".tomostar", ".settings", ".mdoc"))
    }
    work.bind(state.tree, keys, copies=private.union(copies or []))
    # Keep the alignment stack at its owner. Carry it forward only if an
    # operation actually binds it, otherwise it acquires false consumers.
    work.files.update(
        {name: ref for name, ref in state.tree.files.items() if not ref.removable(name)}
    )


def frame_paths(key: str, *, image: bool = False, halves: bool = False) -> list[str]:
    stem = Path(key).stem
    names = [f"proc/{stem}.xml"]
    if image:
        names.append(f"proc/average/{stem}.mrc")
    if halves:
        names.extend(f"proc/average/{p}/{stem}.mrc" for p in ("odd", "even"))
    return names


def open_series(root: Path, rev: str) -> State:
    data = sta_jobs.inspect(root, rev).result
    if data.get("format") != "wedge.warp-series/1":
        raise ValueError(
            "Warp processing needs a registered Warp processing revision. Use RELION extraction with RELION projections."
        )
    return State.model_validate_json(storage.encode(data))


def _setup(c: Recipe, req: AnalysisRequest) -> sta_jobs.Step:
    require(not c.pins, "start Warp from one acquisition")
    spec = Setup.model_validate_json(storage.encode(req.settings))
    acq = spec.acquisition
    ledger = sta_movies.read(acq, req.series)
    require(
        spec.bin_times == 0.0,
        "use the unbinned movie profile before tomogram resampling",
    )
    suffixes = {Path(e.name).suffix for e in ledger.exposures}
    require(
        len(suffixes) == 1 and suffixes <= {".tif", ".tiff", ".mrc"},
        "select a uniform TIFF or MRC acquisition",
    )
    gain = Path(ledger.gain).name if ledger.gain else None
    exposures = tuple(
        e.model_copy(update={"name": "movies/" + Path(e.name).name})
        for e in ledger.exposures
    )
    ledger = ledger.model_copy(update={"exposures": exposures, "gain": gain})
    cal = ledger.calibration
    require(
        cal.defocus_hand is None, "determine defocus hand on the fitted Warp geometry"
    )
    ext = "*" + next(iter(suffixes))
    additions: dict[str, JsonValue] = (
        dict(gain_path=gain, gain_flip_y=ledger.gain_flip_y) if gain else {}
    )
    movie = compile_call(
        settings(
            "create_settings",
            output=FRAME,
            folder_data="movies",
            extension=ext,
            folder_processing="proc",
            angpix=cal.pitch_A,
            bin=spec.bin_times,
            exposure=cal.dose_e_A2,
            **additions,
        )
    )
    tilt = compile_call(
        settings(
            "create_settings",
            output=TILT,
            folder_data="tomostar",
            extension="*.tomostar",
            folder_processing="tilt",
            angpix=cal.pitch_A,
            bin=0.0,
            tomo_dimensions=list(spec.grid_xyz),
            exposure=cal.dose_e_A2,
            **additions,
        )
    )

    def run(work: sta_files.Work) -> State:
        (work.path / "tomostar").mkdir()
        work.external(
            ledger.mdoc, acq.mdoc.source(), "mdoc", acq.mdoc.sha256, writable=True
        )
        if gain and acq.gain:
            work.external(
                gain, acq.gain.source(), "gain", acq.gain.sha256, writable=True
            )
        for item in acq.movies:
            work.external(
                "movies/" + item.source().name, item.source(), "movie", item.sha256
            )
        movie.run(work)
        doc = warp_native.xml((work.path / FRAME).read_bytes(), "Settings")
        warp_native.expect(
            warp_native.options(doc, "Import"),
            DataFolder="movies",
            ProcessingFolder="proc",
            PixelSize=cal.pitch_A,
            BinTimes=spec.bin_times,
            Extension=ext,
            CorrectGain=bool(gain),
            GainPath=gain or "",
            GainFlipY=ledger.gain_flip_y,
            GainFlipX=False,
            GainTranspose=False,
            DosePerAngstromFrame=-cal.dose_e_A2,
        )
        tilt.run(work)
        doc = warp_native.xml((work.path / TILT).read_bytes(), "Settings")
        warp_native.expect(
            warp_native.options(doc, "Import"),
            DataFolder="tomostar",
            ProcessingFolder="tilt",
            PixelSize=cal.pitch_A,
            BinTimes=0,
            Extension="*.tomostar",
            CorrectGain=bool(gain),
            GainPath=gain or "",
            GainFlipY=ledger.gain_flip_y,
            GainFlipX=False,
            GainTranspose=False,
            DosePerAngstromFrame=-cal.dose_e_A2,
        )
        x, y, z = spec.grid_xyz
        warp_native.expect(
            warp_native.options(doc, "Tomo"),
            DimensionsX=x,
            DimensionsY=y,
            DimensionsZ=z,
        )
        for path in (FRAME, TILT):
            work.collect(path, "metadata")
        return State(
            series=req.series,
            acquisition=ledger,
            tree=work.tree,
            grid_xyz=spec.grid_xyz,
            history=("settings",),
            parameters={"bin_times": spec.bin_times},
            next_operations=("warp-frames",),
        )

    return sta_native.step(
        dict(
            acquisition=ledger.model_dump(mode="json"),
            grid_xyz=list(spec.grid_xyz),
            next=["warp-frames"],
        ),
        [movie, tilt],
        run,
        retained=4 * MIB,
        scratch=160 * MIB,
        memory=768 * MIB,
    )


def prepare(root: Path, c: Recipe, req: AnalysisRequest) -> sta_jobs.Step:
    if req.operation == "warp-settings":
        return _setup(c, req)
    require("series" in c.pins, "pin the Warp series revision")
    state = open_series(root, c.pins["series"])
    if req.operation == "warp-relion-views":
        from . import sta_warp_views

        require(
            c.pins.keys() == {"series"} and state.series == req.series,
            "pin the same registered Warp reconstruction",
        )
        return sta_warp_views.prepare(root, state, req)
    require(
        state.series == req.series and req.operation in state.next_operations,
        f"incompatible series or repeated operation {req.operation}, applied steps: {state.history}",
    )
    if req.operation.startswith("warp-match") or req.operation in (
        "warp-threshold",
        "warp-extract",
    ):
        from . import sta_warp_particles

        return sta_warp_particles.prepare(root, c, req, state)
    require(c.pins.keys() == {"series"}, "expected the Warp processing revision only")
    if req.operation in {"warp-frames", "warp-quality", "warp-import"}:
        from . import sta_warp_frames

        return sta_warp_frames.prepare(root, req, state)
    from . import sta_warp_tilt

    return sta_warp_tilt.prepare(root, req, state)


def capture_xml(
    work: sta_files.Work, name: str, folder: str, kind: sta_files.Kind = "metadata"
) -> None:
    """Keep the unmodified native XML and a relocatable view with a relative data path."""
    import re
    from xml.etree import ElementTree as ET

    p = work.path / name
    data = p.read_bytes()
    root = ET.fromstring(data)
    prior = root.get("DataDirectory", "")
    if prior != folder:
        require(
            not prior
            or (work.path / prior).resolve() == (work.path / folder).resolve(),
            f"unexpected source directory in {name}",
        )
        work.collect(f"Reports/{work.revision}/native/{name}", "diagnostic", path=p)
        result, n = re.subn(
            rb' DataDirectory="[^"]*"',
            b' DataDirectory="' + folder.encode() + b'"',
            data,
            count=1,
        )
        require(
            n == 1 and ET.fromstring(result).get("DataDirectory") == folder,
            f"cannot make Warp source path portable in {name}",
        )
        p.write_bytes(result)
    work.collect(name, kind)
