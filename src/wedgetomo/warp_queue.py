"""Archive and replay the single-worker Warp queue without reopening native paths."""

import math
import re
import zipfile
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree as ET

from . import warp_native as native
from .bundle import parse_json
from .geometry import require
from .storage import Record, encode, regular
from .warp_plan import CTF, Run

STATE = "proc/tasks/manager.state.json"
ITEMS = "proc/processed_items.json"
MAX_TEXT = 4 << 20
# Worker command schemas in the qualified .NET 10 and WarpLib 2.0.0.0 build.
_SYSTEM = ", System.Private.CoreLib, Version=10.0.0.0, Culture=neutral, PublicKeyToken=7cec85d7bea7798e"
_WARP = ", WarpLib, Version=2.0.0.0, Culture=neutral, PublicKeyToken=null"
_TYPES = {
    "LoadGainRef": ("String", "Boolean", "Boolean", "Boolean", "String"),
    "LoadStack": ("String", "Decimal", "Int32", "Boolean"),
    "MovieProcessMovement": ("String", "Warp.ProcessingOptionsMovieMovement"),
    "MovieExportMovie": ("String", "Warp.ProcessingOptionsMovieExport"),
    "MovieProcessCTF": ("String", "Warp.ProcessingOptionsMovieCTF"),
    "WaitAsyncTasks": (),
    "GcCollect": (),
    "TomoReconstruct": ("String", "Warp.ProcessingOptionsTomoFullReconstruction"),
}


def _actions(entries: object, expected: list[str]) -> list[list[object]]:
    if not isinstance(entries, list) or len(entries) != len(expected):
        raise ValueError("invalid Warp worker command sequence")
    result = []
    for entry, name in zip(entries, expected, strict=True):
        if (
            not isinstance(entry, dict)
            or entry.keys() != {"Name", "Content"}
            or entry["Name"] != name
        ):
            raise ValueError("unexpected Warp worker action")
        content = entry["Content"]
        signature = [
            key + _WARP if key.startswith("Warp.") else "System." + key + _SYSTEM
            for key in _TYPES[name]
        ]
        if (
            not isinstance(content, list)
            or len(content) != 2 * len(signature)
            or content[::2] != signature
        ):
            raise ValueError("unexpected Warp worker arguments")
        result.append(content[1::2])
    return result


def task(run: Run, i: int) -> str:
    return f"{i:07}-{'ctf' if run.profile == CTF else 'motion'}-v{i:04}"


def resolved(run: Run) -> str:
    return (
        "proc/ctf_movies.settings"
        if run.profile == CTF
        else "proc/motion_frameseries.settings"
    )


def inventory(run: Run, pid: int) -> dict[str, int]:
    """Only fixed names. No paths are taken from the archive or from Warp XML."""
    names = {
        name: MAX_TEXT
        for name in (
            "frame.settings",
            "worker.log",
            resolved(run),
            STATE,
            ITEMS,
            f"proc/tasks/logs/local-{pid}-gpu0.exit",
        )
    }
    for i in range(len(run.views)):
        prefix = f"v{i:04}"
        name = task(run, i)
        names.update(
            {
                n: MAX_TEXT
                for n in (
                    f"proc/{prefix}.xml",
                    f"proc/tasks/done/{name}.json",
                    f"proc/logs/{name}.log",
                )
            }
        )
        if run.profile == CTF:
            names[f"proc/powerspectrum/{prefix}.mrc"] = (
                1024 + 4 * (run.window // 2) * run.window
            )
        else:
            names[f"proc/average/{prefix}_motion.json"] = MAX_TEXT
            for half in ("", "odd/", "even/"):
                names[f"proc/average/{half}{prefix}.mrc"] = 1024 + 2 * math.prod(run.xy)
    return names


def check_live(folder: Path, pid: int, count: int, names: dict[str, int]) -> None:
    """Verify a completed queue and its fixed output inventory before archival."""
    queue = folder / "proc/tasks"
    current = queue / "running" / f"local-{pid}-gpu0"
    empty = {"failed", "pending", "sick", "poisoned", "blacklisted_nodes"}
    require(
        (folder / "complete").read_bytes() == f"{pid} {count}\n".encode()
        and not any(p.is_symlink() for p in folder.rglob("*"))
        and {p.name for p in queue.iterdir()}
        == {*empty, "manager.state.json", "done", "heartbeat", "logs", "running"}
        and not any(any((queue / n).iterdir()) for n in empty)
        and list((queue / "running").iterdir()) == [current]
        and (current / "hostname").read_text().strip(),
        "unexpected Warp worker or incomplete queue",
    )
    transient = {current / "hostname"}
    for location, pattern in (
        (current, r"hb-\d{12}"),
        (queue / "heartbeat", r"tick-\d{12}"),
    ):
        for f in location.iterdir():
            if f not in transient:
                require(
                    regular(f)
                    and re.fullmatch(pattern, f.name)
                    and not f.stat().st_size,
                    "invalid Warp worker heartbeat",
                )
                transient.add(f)
    require(
        {f for f in (folder / "proc").rglob("*") if f.is_file()}
        == {folder / n for n in names if n.startswith("proc/")} | transient,
        "unexpected, stale or missing Warp result",
    )


def save(directory: Path, run: Run, pid: int, log: str, binding: Record) -> Path:
    """Validate the live queue, preserving all settings, done records and native results."""
    folder = directory / run.folder
    names = inventory(run, pid)
    check_live(folder, pid, len(run.views), names)
    target = directory / run.archive
    with zipfile.ZipFile(target, "x") as out:
        out.writestr("manager.log", log.encode("utf8"))
        out.writestr("inputs.json", (encode(binding) + "\n").encode())
        for name, limit in names.items():
            item = folder / name
            require(
                regular(item) and item.stat().st_size <= limit,
                f"missing or excessive Warp output {name}",
            )
            out.write(item, name)
    return target


def settings(z: zipfile.ZipFile, run: Run) -> None:
    check_settings(z.read, run)


def check_settings(read: Callable[[str], bytes], run: Run) -> None:
    for path in ("frame.settings", resolved(run)):
        tree = native.xml(read(path), "Settings")
        native.expect(
            native.options(tree, "Import"),
            DataFolder="movies",
            ProcessingFolder="proc",
            Extension="*.mrc",
            BinTimes=0,
            PixelSize=run.pitch,
            DosePerAngstromFrame=-run.dose,
            CorrectGain=False,
            GainPath="",
            GainFlipX=False,
            GainFlipY=False,
            GainTranspose=False,
            CorrectDefects=False,
            DefectsPath="",
            DoRecursiveSearch=False,
        )
    grids = native.options(tree, "Grids")
    if run.profile == CTF:
        native.expect(grids, CTFX=1, CTFY=1, CTFZ=1)
        native.expect(
            native.options(tree, "CTF"),
            Window=run.window,
            RangeMin=30,
            RangeMax=10,
            Voltage=300,
            Cs=2.7,
            Amplitude=run.amplitude,
            ZMin=0.5,
            ZMax=run.defocus_max,
            DoPhase=run.phase,
            UseMovieSum=False,
        )
    else:
        native.expect(grids, MovementX=1, MovementY=1, MovementZ=3)
        native.expect(
            native.options(tree, "Movement"), RangeMin=500, RangeMax=10, Bfactor=-500
        )
        native.expect(
            native.options(tree, "Export"),
            DoAverage=True,
            DoStack=False,
            DoDeconvolve=False,
            DoDenoise=True,
            StackGroupSize=1,
            SkipFirstN=0,
            SkipLastN=0,
        )


def check_names(z: zipfile.ZipFile, run: Run, pid: int) -> None:
    names = inventory(run, pid)
    names.update({"manager.log": MAX_TEXT, "inputs.json": MAX_TEXT})
    require(
        len(z.infolist()) == len(names)
        and {item.filename for item in z.infolist()} == names.keys()
        and all(
            item.compress_type == zipfile.ZIP_STORED
            and not item.flag_bits & 1
            and item.compress_size == item.file_size <= names[item.filename]
            for item in z.infolist()
        ),
        "unexpected Warp archive content",
    )


def inspect(
    z: zipfile.ZipFile, run: Run, report: Record, binding: Record
) -> dict[str, Record]:
    pid = report["native_worker"]["pid"]
    check_names(z, run, pid)
    require(
        z.read("inputs.json") == (encode(binding) + "\n").encode()
        and parse_json(z.read(STATE).decode("utf-8-sig"))
        == {"host_failures": {}, "task_failures": {}}
        and z.read(f"proc/tasks/logs/local-{pid}-gpu0.exit") == b"queue empty",
        "Warp input or queue completion differs",
    )
    settings(z, run)
    log = z.read("manager.log").decode("utf8").splitlines()
    n = len(run.views)
    command = "fs_ctf" if run.profile == CTF else "fs_motion"
    require(
        log[-2:] == [f"Finished: {n} processed, 0 failed", "Saving settings... Done"]
        and sum("Finished:" in line or "failed" in line.lower() for line in log) == 1
        and f"Running command {command} with:" in log
        and f"{n}/{n}, previous metadata found for 0" in log
        and f"Distributing {n} item(s); workers provisioned externally..." in log
        and "external_provisioner = True" in log
        and "device_list = { 0 }" in log
        and not re.search(
            r"error|fail|exception", z.read("worker.log").decode("utf8"), re.I
        ),
        "Warp manager or GPU worker reported unexpected work",
    )
    items = parse_json(z.read(ITEMS).decode("utf-8-sig"))
    if (
        not isinstance(items, list)
        or len(items) != n
        or not all(
            isinstance(row, dict)
            and type(row.get("ProcessingStatus")) is int
            and row["ProcessingStatus"] == 1
            and isinstance(row.get("Path"), str)
            for row in items
        )
    ):
        raise ValueError("missing processed Warp items")
    by_file = {row["Path"]: row for row in items}
    require(
        by_file.keys() == {f"v{i:04}.mrc" for i in range(n)},
        "incorrect Warp item identities",
    )
    return by_file


def check_parameters(
    run: Run, frames: int, op: str, doc: ET.Element, record: Record | None = None
) -> None:
    export = op == "MovieExportMovie"
    fit = op == "MovieProcessCTF"
    part = (
        "OptionsMovieExport" if export else "OptionsCTF" if fit else "OptionsMovement"
    )
    conf = native.options(doc, part)
    common: Record = dict(
        PixelSize=run.pitch,
        BinTimes=0,
        DosePerAngstromFrame=-run.dose,
        GainPath="",
        GainHash="",
        GainTranspose=False,
        GainFlipX=False,
        GainFlipY=False,
        DefectsPath="",
        DefectsHash="",
        EERGroupFrames=0,
    )

    if export:
        common.update(
            DoAverage=True,
            DoStack=False,
            DoDeconv=False,
            DoDenoise=True,
            DoDenoiseDeconv=False,
            DeconvolutionStrength=1,
            DeconvolutionFalloff=1,
            HighpassAngstrom=0,
            SkipFirstN=0,
            SkipLastN=0,
            StackGroupSize=1,
        )
    else:
        depth = 1 if fit else 3
        if record is not None:
            native.fields(record, GridDims=dict(X=1, Y=1, Z=depth))
        native.expect(conf, GridDims=f"1,1,{depth}")
        common.update(
            RangeMin=2 * run.pitch / (30 if fit else 500), RangeMax=2 * run.pitch / 10
        )
        if fit:
            common.update(
                Window=run.window,
                Voltage=300,
                Cs=2.7,
                Cc=2.7,
                Amplitude=run.amplitude,
                DoPhase=run.phase,
                UseMovieSum=False,
                ZMin=0.5,
                ZMax=run.defocus_max,
            )
        else:
            common.update(Bfactor=-500)
    native.expect(conf, **common)
    expected_keys = common.keys() | {"Dimensions"} | (set() if export else {"GridDims"})
    require(conf.keys() == expected_keys, "unexpected Warp processing parameters")
    dims: Record = {}
    if record is not None:
        native.fields(
            record,
            DownsampleFactor=1,
            PixelSizeMean=run.pitch,
            BinnedPixelSizeMean=run.pitch,
            **common,
        )
        require(
            record.keys()
            == expected_keys
            | {"PixelSizeMean", "BinnedPixelSizeMean", "DownsampleFactor"},
            "unexpected Warp processing parameters",
        )
        dims = record.get("Dimensions", {})
        if not isinstance(dims, dict) or dims.keys() != set("XYZ"):
            raise ValueError("incomplete Warp field of view")
    text = conf.get("Dimensions", "").split(",")
    expected = (
        (0.0, 0.0, 0.0)
        if export
        else (run.xy[0] * run.pitch, run.xy[1] * run.pitch, float(frames))
    )
    if len(text) != 3:
        raise ValueError("incomplete Warp field of view")
    for k, unit, reference in zip("XYZ", text, expected, strict=True):
        native.expect({k: unit}, **{k: reference})
        if record is not None:
            native.fields(dims, **{k: reference})


def verify_task(
    z: zipfile.ZipFile, run: Run, i: int, report: Record, item: Record
) -> ET.Element:
    base = f"v{i:04}"
    name = task(run, i)
    doc = native.xml(z.read(f"proc/{base}.xml"), "Movie")
    row = parse_json(z.read(f"proc/tasks/done/{name}.json").decode("utf-8-sig"))
    if not isinstance(row, dict):
        raise ValueError("invalid Warp completion record")
    native.fields(
        row,
        TaskId=name,
        Stage="preprocess",
        RequiresGpu=True,
        RetryCount=0,
        MaxRuntimeSeconds=0,
        InitFingerprint="0F106AC7AEE99675AE5EBF5222D41487214C145E8B7EFDD7BA64DDA641C20E81",
    )
    require(
        all(k in row and row[k] is None for k in ("Result", "Error", "FailedOnHost")),
        "unsuccessful Warp queue result",
    )
    stamp = datetime.fromisoformat(row["CreatedAt"])
    require(
        stamp.tzinfo
        and report["capture_start_ns"]
        <= stamp.timestamp() * 1e9
        <= report["capture_end_ns"],
        "Warp task outside supervised interval",
    )
    fit = run.profile == CTF
    ops = ["MovieProcessCTF"] if fit else ["MovieProcessMovement", "MovieExportMovie"]
    init = _actions(row["Init"], ["LoadGainRef"])
    steps = _actions(
        row["Main"],
        ["LoadStack", *ops, *([] if fit else ["WaitAsyncTasks"]), "GcCollect"],
    )
    require(
        encode(init[0]) == encode(["", False, False, False, ""]),
        "unexpected Warp gain or execution sequence",
    )
    raw, scale, group, as_patient = steps[0]
    if not isinstance(raw, str):
        raise ValueError("missing Warp detector path")
    data = Path(raw)
    directory = data.parent.parent
    require(
        data.is_absolute()
        and ".." not in data.parts
        and directory.name == run.folder
        and directory.parent.name == report["attempt"]
        and data == directory / "movies" / (base + ".mrc")
        and type(scale) is int
        and scale == 1
        and type(group) is int
        and group == -40
        and as_patient is True
        and doc.get("DataDirectory") == str(data.parent)
        and doc.get("MagnificationCorrection") == "1, 0, 0, 1",
        "Warp input differs from the staged detector image",
    )
    target = directory / "proc" / data.name
    native.expect(
        doc.attrib,
        UnselectFilter=False,
        UnselectManual="null",
        MaskPercentage=-1,
        Bfactor=0,
        Weight=1,
    )
    frames = run.frame_counts[i]
    for j, op in enumerate(ops, 1):
        dest, config = steps[j]
        if dest != str(target) or not isinstance(config, dict):
            raise ValueError("Warp result identity changed")
        check_parameters(run, frames, op, doc, config)
    log = z.read(f"proc/logs/{name}.log").decode("utf8")
    w, h = run.xy
    messages = [
        f"Loaded stack: {w}, {h}, {frames}, normal, real, 1 A/px, ID = -1, 1",
        f"Processed {'CTF' if fit else 'movement'} for {target}",
    ]
    if not fit:
        messages.append(f"Exported movie for {target}")
    require(
        not re.search(r"error|fail|exception", log, re.I)
        and log.rstrip().endswith("Garbage collection performed")
        and all(log.count(x) == 1 for x in messages)
        and all(
            log.index(a) < log.index(b)
            for a, b in zip(messages, messages[1:], strict=False)
        )
        and log.count("Loaded stack:") == log.count("Processed ") == 1
        and log.count("Exported movie for ") == int(not fit),
        "inconsistent native Warp processing log",
    )
    if fit:
        require(
            doc.find("OptionsMovieExport") is None
            and doc.find("OptionsMovement") is None,
            "unexpected motion on a CTF input",
        )
    else:
        require(
            doc.find("OptionsCTF") is None
            and native.grid(doc, "DoseBfacs") == (0.0,)
            and native.grid(doc, "DoseWeights") == (1.0,),
            "unrequested CTF or dose profile",
        )
    native.summary(doc, item, fit)
    return doc
