"""Temporary scientific files owned by one local job and its stopped workers."""

import os
import re
from pathlib import Path

from . import transfer
from .execution import Execution, Product
from .geometry import require
from .storage import Record, regular, sync_dir

# Fixed auxiliary files written by the qualified AreTomo3 command, outside
# the outputs that belong to the permanent native archive.
ARETOMO_AUXILIARY = {
    "out/MdocDone.txt",
    "out/TiltSeries_TimeStamp.csv",
    "tmp/scene_Thick.mrc",
    "tmp/scene_Thick_CC.csv",
}
# AreTomo3 uses a space, a backtick or a single non-UTF-8 byte as a log
# prefix. Discover it on disk so the saved attempt plan stays valid UTF-8.
_ARETOMO_LOG = re.compile(rb"out/[ `\x80-\xff]_Log")
# A Warp worker ID and tick are assigned by the program, after planning.
_QUEUE = re.compile(
    r"(warp-motion|warp-dose|warp-ctf|tilts)/proc/tasks/"
    r"(?:logs/local-[0-9]+-gpu0\.exit|heartbeat/tick-[0-9]{12}|"
    r"running/local-[0-9]+-gpu0/(?:hostname|hb-[0-9]{12}))"
)


def prepare(root: Path, directory: Path) -> Record:
    owner = transfer.prepare(root, directory)
    info = directory.lstat()
    return {**owner, "work": {"device": info.st_dev, "inode": info.st_ino}}


def collect(ctx: Execution, product: Product) -> None:
    """Turn the already verified work products into one private object directory."""
    directory = ctx.directory
    owner = ctx.plan["work_owner"]
    transfer._owned(directory, owner["work"])
    stage = directory / "incoming"
    transfer._owned(stage, owner)
    require(not any(stage.iterdir()), "unexpected files in private publication")
    names = set(ctx.plan["working_files"])
    for role, path in product.files.items():
        require(
            role in names and path == directory / role and regular(path),
            f"unexpected scientific product: {path}",
        )
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
        # The worker is finished. Publication rechecks these files against the
        # validated product digests at their final locations, inside the commit.
        path.rename(stage / role)
        ctx.receipts.pop(role, None)
        product.files[role] = stage / role
    sync_dir(directory)


def retire(directory: Path, plan: Record) -> None:
    """After worker verification, drop only named intermediates for this attempt."""
    transfer._owned(directory, plan["work_owner"]["work"])
    names = set(plan["working_files"])
    aretomo = ARETOMO_AUXILIARY <= names
    folders = {p for name in names for p in Path(name).parents}
    roots = {name.split("/")[0] for name in names if "/" in name}
    if "out" in roots:
        folders.add(Path("log"))
    if "tilts" in roots:
        # Warp creates this directory even when import writes no log file.
        folders.add(Path("tilts/proc/logs"))
    for root in roots & {"warp-motion", "warp-ctf", "warp-dose", "tilts"}:
        base = Path(root) / "proc/tasks"
        folders.update(
            base / name
            for name in (
                "running",
                "failed",
                "pending",
                "sick",
                "poisoned",
                "blacklisted_nodes",
                "heartbeat",
                "logs",
            )
        )
        # The same assignment can be pending when a worker stops.
        for name in tuple(names):
            if name.startswith(f"{root}/proc/tasks/done/"):
                for state in ("pending", "failed", "sick", "poisoned"):
                    names.add(name.replace("/done/", f"/{state}/"))

    def visit(folder: Path) -> None:
        for path in folder.iterdir():
            rel = path.relative_to(directory)
            name = rel.as_posix()
            if aretomo and _ARETOMO_LOG.fullmatch(os.fsencode(name)):
                folders.add(rel)
                prefix = path.name[0]
                names.update(f"{name}/{prefix}_{kind}_GL.csv" for kind in ("AT", "MC"))
            worker = _QUEUE.fullmatch(name)
            if name in names or worker and worker[1] in roots:
                require(
                    regular(path), f"unexpected working file, preserve {str(path)!r}"
                )
                transfer._remove(path)
            elif rel in folders or (
                rel.parts[0] in roots
                and re.fullmatch(r"[^/]+/proc/tasks/running/local-[0-9]+-gpu0", name)
            ):
                require(
                    path.is_dir() and not path.is_symlink(),
                    f"preserve unexpected folder {str(path)!r}",
                )
                visit(path)
                if not any(path.iterdir()):
                    transfer._remove(path, empty_directory=True)

    visit(directory)
    sync_dir(directory)
