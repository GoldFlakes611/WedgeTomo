"""Strict reader replay and measurement on the immutable aligned selection."""

import math
import re
import shutil
import struct
import time
from pathlib import Path

import mrcfile
import numpy as np

from .alignment import Solution, check_stats, check_title, label
from .bundle import Bundle
from .density import linear_check, weighted_check
from .execution import Execution, Product
from .geometry import CENTER, Pixels, errors, measure, read_mrc, require
from .readers import check_log, check_reader, controls, stage_reader, volume_path
from .storage import Record, digest


def slab_check(volume: Pixels, b: Bundle) -> None:
    """Challenge local matches against global peaks in all twelve y bands."""
    peaks = []
    for _, y, _ in b.landmarks_A:
        start = round(y / b.pixel_A + CENTER[1]) - 5
        slab = volume[:, start : start + 11, :]
        z, row, x = np.unravel_index(np.argmin(slab), slab.shape)
        peaks.append(((np.array([x, row + start, z]) - CENTER) * b.pixel_A).tolist())
    errors(b.landmarks_A, peaks)


def relion_title(path: Path, interval: tuple[int, int] | None) -> str:
    # rwMRC.h writes one C-locale label using localtime. The child runs
    # with TZ=UTC0. Check freshness on publication only, never on replay.
    with mrcfile.open(path, header_only=True) as f:
        stamp = bytes(f.header.label[0]).decode("ascii")
        require(
            f.header.nlabl == 1
            and re.fullmatch(
                r"Relion    \d{2}-[A-Z][a-z]{2}-\d{2}  \d{2}:\d{2}:\d{2}", stamp
            ),
            "unexpected RELION output label",
        )
    if interval is not None:
        start, end = interval
        require(0 <= end - start <= 3602, "clock changed during RELION run")
        for second in range(start, end + 1):
            t = time.gmtime(second)
            month = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()[
                t.tm_mon - 1
            ]
            if stamp == time.strftime(f"Relion    %d-{month}-%y  %H:%M:%S", t):
                return stamp
        raise ValueError("stale RELION output timestamp")
    return stamp


def check_tilt_report(log: str, source: Path, output: Path) -> None:
    """Match the input/output summaries to the saved float headers and title."""
    lines = [" ".join(s.split()) for s in log.splitlines() if s.strip()]
    prefix = "Mode: 2 Min, max, mean: "
    summaries = [s.removeprefix(prefix) for s in lines if s.startswith(prefix)]
    for path, fields in zip((source, output), summaries, strict=True):
        with path.open("rb") as f:
            header = f.read(1024)
        reported = tuple(map(float, fields.split()))
        low, high, mean = reported
        require(
            low <= mean <= high
            and all(
                math.isclose(x, y, rel_tol=0.000051, abs_tol=1e-6)
                for x, y in zip(
                    reported, struct.unpack_from("<3f", header, 76), strict=True
                )
            ),
            f"Tilt statistics disagree with {path.name}",
        )
    with output.open("rb") as f:
        f.seek(304)
        title = " ".join(f.read(80).decode("ascii").split())
    require(
        [s for s in lines if s.startswith("TILT:")] == [title],
        "Tilt title disagrees with output header",
    )


def validate(
    path: Path,
    engine: str,
    b: Bundle,
    stack: Pixels,
    attempt: str,
    *,
    interval: tuple[int, int] | None = None,
) -> Record:
    report = measure(path, engine, b.landmarks_A)
    shape = (160, 64, 160) if engine == "imod" else (64, 160, 160)
    volume = read_mrc(path, shape, native=engine)
    check_stats(path, volume, rms_optional=engine == "imod")
    angles = [view.angle_deg for view in b.selected()]
    if engine == "imod":
        check_title(path, attempt, b"TILT:", interval)
        volume = volume.transpose(1, 0, 2)[::-1]
        report["signal"] = weighted_check(stack, volume, angles)
    else:
        report["native_title"] = relion_title(path, interval)
        report["signal"] = linear_check(stack, volume, angles)
    slab_check(volume, b)
    return report


def stage(
    ctx: Execution,
    engine: str,
    b: Bundle,
    solution: Solution,
    source: Path,
) -> None:
    """Copy and check the exact reader inputs before local or scheduler dispatch."""
    d = ctx.directory
    rows = solution.rows(b)
    aligned = d / "aligned.mrc"
    with source.open("rb") as inp, aligned.open("xb") as out:
        shutil.copyfileobj(inp, out)
    require(
        digest(aligned) == ctx.plan["inherited"]["digests"]["aligned.mrc"],
        "changed aligned input",
    )
    if engine == "imod":
        # Stamp only a private header. Tilt carries the label into its output.
        with mrcfile.open(aligned, mode="r+") as f:
            f.header.label[:] = b""
            f.header.label[0] = label(ctx.attempt)
            f.header.nlabl = 1
    argv = stage_reader(d, engine, rows)
    require(argv[1:] == ctx.plan["commands"][0][1:], "native arguments changed")
    stack = read_mrc(aligned, (31, 160, 160), native="aligned")
    solution.verify(b, solution.source, stack)
    check_reader(d, engine, rows, {t.uid: t.sha256 for t in solution.transforms})
    path = d / volume_path(engine)
    require(not path.exists() and not path.is_symlink(), "stale reconstruction")


def reconstruct(
    ctx: Execution,
    engine: str,
    revision: str,
    b: Bundle,
    solution: Solution,
    source: Path,
    *,
    interval: tuple[int, int] | None = None,
) -> Product:
    if interval is None:
        stage(ctx, engine, b, solution, source)
    d = ctx.directory
    rows = solution.rows(b)
    hashes = {t.uid: t.sha256 for t in solution.transforms}
    aligned = d / "aligned.mrc"
    stack = read_mrc(aligned, (31, 160, 160), native="aligned")
    solution.verify(b, solution.source, stack)
    check_reader(d, engine, rows, hashes)
    path = d / volume_path(engine)
    started = int(time.time())
    log = ctx.run(d / "tilt.in" if engine == "imod" else None)
    finished = int(time.time())
    check_log(engine, log, rows, ctx.attempt)
    check_reader(d, engine, rows, hashes)
    solution.verify(
        b, solution.source, read_mrc(aligned, (31, 160, 160), native="aligned")
    )
    report = validate(
        path, engine, b, stack, ctx.attempt, interval=interval or (started, finished)
    )
    if engine == "imod":
        check_tilt_report(log, aligned, path)
    _, texts = controls(engine, rows)
    files = {name: d / name for name in texts}
    expected = set(texts) | {"run.log", "aligned.mrc", volume_path(engine)}
    if engine == "relion":
        for row in rows:
            name = f"{row.uid}.mrc"
            files[name] = d / name
            expected.add(name)
    require(
        {f.relative_to(d).as_posix() for f in d.rglob("*") if f.is_file()} == expected,
        "unexpected reconstruction files",
    )
    files["volume.mrc"] = path
    return Product(engine, metadata(engine, revision, b, solution, report), files)


def metadata(
    engine: str, revision: str, b: Bundle, solution: Solution, report: Record
) -> Record:
    return {
        "alignment": revision,
        "source": solution.source,
        "ordered_ids": list(b.selection),
        "excluded": solution.excluded,
        "history": list(solution.history),
        "aligned_planes": {t.uid: t.sha256 for t in solution.transforms},
        "pixel_A": solution.pixel_A,
        "frame": solution.frame,
        "native_axes": ["x", "-z", "y"] if engine == "imod" else ["x", "y", "z"],
        "center_xyz": list(CENTER),
        "algorithm": "radial weighted backprojection"
        if engine == "imod"
        else "unweighted real-space, per-image DC removed",
        "ctf_corrected": False,
        "dose_weighted": False,
        "measurements": report,
    }
