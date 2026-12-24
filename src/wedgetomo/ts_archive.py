"""Retained Warp tilt inputs, worker results and numerical readback on the receiver."""

import math
import re
import struct
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import pixelio, snapshot, ts_xml, warp_driver
from . import science as s
from . import ts_plan as plan
from . import warp_native as native
from . import warp_queue as queue
from .bundle import parse_json
from .geometry import require
from .storage import Record, regular

INPUTS = "inputs.json"
DONE = "proc/tasks/done/0000000-reconstruct-S4.json"
LOG = "proc/logs/0000000-reconstruct-S4.log"


@dataclass(frozen=True)
class Imported:
    xml: bytes
    settings: bytes
    geometry: Record


def inventory(cfg: plan.Series, pid: int | None) -> dict[str, int]:
    names = {*cfg.controls(), plan.XML, plan.SETTINGS, queue.ITEMS}
    if pid is None:
        names.update(
            ("import.xml", "import.json", *(f"import-{i}.log" for i in range(3)))
        )
    else:
        names.update(
            (
                queue.STATE,
                LOG,
                DONE,
                "worker.log",
                "transferred.xml",
                f"proc/tasks/logs/local-{pid}-gpu0.exit",
                cfg.raw,
                cfg.raw[:-3] + "png",
            )
        )
    result = dict.fromkeys(names, queue.MAX_TEXT)
    if pid is not None:
        result[cfg.raw] = 1024 + 2 * 512 * 512 * plan.DEPTH
    return result


def save(
    directory: Path, m: s.Member, cfg: plan.Series, log: str, pid: int | None
) -> Path:
    folder = directory / "tilts"
    names = inventory(cfg, pid)
    if pid is not None:
        queue.check_live(folder, pid, 1, names)
    output = directory / (plan.ALIGNMENT if pid is None else plan.NATIVE)
    with zipfile.ZipFile(output, "x") as z:
        z.writestr(INPUTS, cfg.binding(m))
        z.writestr("manager.log", log.encode())
        for name, limit in sorted(names.items()):
            p = folder / name
            require(
                regular(p) and p.stat().st_size <= limit,
                f"missing or excessive Warp result {name}",
            )
            z.write(p, name)
    return output


def inspect(z: zipfile.ZipFile, m: s.Member, cfg: plan.Series, pid: int | None) -> None:
    entries = inventory(cfg, pid)
    entries.update({INPUTS: queue.MAX_TEXT, "manager.log": queue.MAX_TEXT})
    require(
        len(z.infolist()) == len(entries)
        and set(z.namelist()) == entries.keys()
        and all(
            f.compress_type == zipfile.ZIP_STORED
            and not f.flag_bits & 1
            and f.compress_size == f.file_size <= entries[f.filename]
            for f in z.infolist()
        ),
        "incomplete Warp tilt archive",
    )
    require(
        z.read(INPUTS) == cfg.binding(m)
        and all(z.read(name) == value for name, value in cfg.controls().items()),
        "Warp transfer disagrees with original views or fixed poses",
    )
    ts_xml.settings(z.read(plan.SETTINGS), cfg)
    ts_xml.summary(z.read(queue.ITEMS), cfg, z.read(plan.XML))


def import_series(z: zipfile.ZipFile, m: s.Member, *, strict: bool) -> plan.Series:
    # Later selections can retain an earlier import as evidence. Only an
    # identical ordered selection can submit it for reconstruction.
    ids = None
    if not strict:
        require(
            z.getinfo(INPUTS).file_size <= queue.MAX_TEXT, "oversized Warp input record"
        )
        binding = parse_json(z.read(INPUTS).decode())
        if not isinstance(binding, dict) or not isinstance(binding.get("views"), list):
            raise ValueError("missing Warp tilt identity table")
        ids = tuple(row["view"] for row in binding["views"])
    return plan.series(m, correct=False, ids=ids)


def imported(z: zipfile.ZipFile, m: s.Member, *, strict: bool) -> Imported:
    cfg = import_series(z, m, strict=strict)
    inspect(z, m, cfg, None)
    xml = z.read(plan.XML)
    require(z.read("import.xml") == xml, "tilt series changed on Warp reload")
    ts_xml.summary(z.read("import.json"), cfg, xml)
    details = ts_xml.geometry(xml, cfg, corrected=False)
    for i, (program, *_) in enumerate(warp_driver.tilt_commands(str(cfg.pitch), False)):
        text = z.read(f"import-{i}.log").decode("utf-8-sig")
        require(
            f"Running command {program} with:" in text
            and "1 files found" in text
            and not re.search(r"exception|failed|error:", text, re.I),
            f"missing Warp {program} completion",
        )
        if i == 1:
            require(
                "previous metadata found for 0" in text
                and "Finished processing" in text,
                "stale or incomplete Warp alignment import",
            )
        if i == 2:
            n = len(cfg.rows)
            require(
                "previous metadata found for 1" in text
                and f"Number of used tilts:\n{n}.0 - {n}.0:" in text,
                "Warp did not reload the entire tilt selection",
            )
    return Imported(xml, z.read(plan.SETTINGS), details)


def read_import(root: Path, m: s.Member, *, strict: bool) -> Imported:
    try:
        with (
            snapshot.open_asset(root, m.resources()[plan.ALIGNMENT]) as source,
            zipfile.ZipFile(source) as z,
        ):
            return imported(z, m, strict=strict)
    except (zipfile.BadZipFile, KeyError, TypeError, IndexError, EOFError) as exc:
        raise ValueError("invalid Warp tilt import archive") from exc


def _worker(z: zipfile.ZipFile, cfg: plan.Series, pid: int) -> None:
    """Check the options actually passed into WarpLib, including physical dimensions."""
    job = parse_json(z.read(DONE).decode("utf-8-sig"))
    if not isinstance(job, dict):
        raise ValueError("invalid Warp reconstruction receipt")
    native.fields(
        job,
        TaskId="0000000-reconstruct-S4",
        Stage="preprocess",
        RequiresGpu=True,
        Init=[],
        RetryCount=0,
        Error=None,
        FailedOnHost=None,
    )
    task, _ = queue._actions(job.get("Main"), ["TomoReconstruct", "GcCollect"])
    path, options = task
    if (
        not isinstance(path, str)
        or not path.endswith("/proc/S4.tomostar")
        or not isinstance(options, dict)
    ):
        raise ValueError("unknown reconstructed tilt series")
    expected: Record = dict(
        OverwriteFiles=True,
        Invert=False,
        Normalize=True,
        DoDeconv=False,
        DeconvStrength=1,
        DeconvFalloff=1,
        DeconvHighpass=300,
        SubVolumeSize=64,
        SubVolumePadding=1,
        PrepareDenoising=False,
        PrepareDenoisingFrames=False,
        PrepareDenoisingTilts=False,
        KeepOnlyFullVoxels=False,
        DimensionsPhysical=dict(
            X=int(512 * cfg.pitch),
            Y=int(512 * cfg.pitch),
            Z=int(plan.DEPTH * cfg.pitch),
        ),
        PixelSize=cfg.pitch,
        BinTimes=0,
        EERGroupFrames=0,
        GainPath="",
        GainHash="",
        GainFlipX=False,
        GainFlipY=False,
        GainTranspose=False,
        DefectsPath="",
        DefectsHash="",
        Dimensions=dict(X=512, Y=512, Z=plan.DEPTH),
        PixelSizeMean=cfg.pitch,
        DownsampleFactor=1,
        BinnedPixelSizeMean=cfg.pitch,
    )
    require(options.keys() == expected.keys(), "unexpected Warp reconstruction options")
    native.fields(options, **expected)
    log = z.read("manager.log").decode("utf-8-sig").splitlines()
    worker = z.read(LOG).decode("utf-8-sig").splitlines()
    require(
        parse_json(z.read(queue.STATE).decode("utf-8-sig"))
        == {"host_failures": {}, "task_failures": {}}
        and z.read(f"proc/tasks/logs/local-{pid}-gpu0.exit") == b"queue empty"
        and "Running command ts_reconstruct with:" in log
        and "1/1, previous metadata found for 1" in log
        and "Distributing 1 item(s); workers provisioned externally..." in log
        and "device_list = { 0 }" in log
        and "external_provisioner = True" in log
        and log[-1:] == ["Finished: 1 processed, 0 failed"]
        and not re.search(
            r"error|exception|fail", z.read("worker.log").decode("utf8"), re.I
        )
        and any(s.endswith("Reconstructed full tomogram for " + path) for s in worker)
        and all(
            any(s.endswith(label) for s in worker)
            for label in ("Loading...", "Reconstructing...", "Writing...", "Done.")
        ),
        "missing successful Warp reconstruction or CUDA queue completion",
    )


def reconstructed(
    z: zipfile.ZipFile, m: s.Member, cfg: plan.Series, source: Imported, pid: int
) -> Record:
    inspect(z, m, cfg, pid)
    require(
        z.read(plan.SETTINGS) == source.settings, "Warp settings changed after import"
    )
    _worker(z, cfg, pid)
    raw = z.read("transferred.xml")
    directory = native.xml(raw, "TiltSeries").get("DataDirectory", "")
    require(
        directory.endswith("/data")
        and raw == ts_xml.transfer(source.xml, cfg, directory),
        "changed optical settings or alignment before Warp reconstruction",
    )
    ts_xml.geometry(raw, cfg, corrected=True)
    details = ts_xml.geometry(z.read(plan.XML), cfg, corrected=True)
    require(details == source.geometry, "Warp changed the imported alignment")
    return details


def planes(
    z: zipfile.ZipFile, cfg: plan.Series, check: Callable[[], None]
) -> Iterator[pixelio.Float]:
    """Warp writes XYZ in stored mode 12 with geometric origin supplied separately."""
    shape = (512, 512, plan.DEPTH)
    with z.open(cfg.raw) as stream:
        raw = stream.read(1024)
        require(
            z.getinfo(cfg.raw).file_size == 1024 + math.prod(shape) * 2
            and len(raw) == 1024
            and struct.unpack_from("<10i", raw) == (*shape, 12, 0, 0, 0, *shape)
            and struct.unpack_from("<6f3i", raw, 40)
            == (*(n * cfg.pitch for n in shape), 90, 90, 90, 1, 2, 3)
            and raw[84:208] == bytes(124)
            and raw[208:216] == b"MAP DA\0\0"
            and raw[216:] == bytes(808),
            "invalid Warp volume dimensions, sampling, axes or origin",
        )
        low, high = math.inf, -math.inf
        for _ in range(plan.DEPTH):
            check()
            pixels = (
                np.frombuffer(stream.read(2 * 512 * 512), dtype="<f2")
                .reshape(512, 512)
                .astype("<f4")
            )
            require(np.isfinite(pixels).all(), "nonfinite Warp reconstruction")
            low = min(low, float(pixels.min()))
            high = max(high, float(pixels.max()))
            yield pixels
        a, b = struct.unpack_from("<2f", raw, 76)
        require(
            not stream.read(1)
            and low < high
            and np.array_equal(np.asarray([a, b], dtype="<f2"), [low, high]),
            "empty Warp volume or incorrect intensity bounds",
        )
