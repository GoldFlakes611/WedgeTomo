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
# For MRC input the 2.2.2 logging code uses an unset MDOC stem. Multiple
# non-UTF-8 bytes are possible. Discover the directory and remove only
# native CSV files with the identical prefix in this private attempt.
_ARETOMO_LOG = re.compile(rb"out/[ `\x80-\xff]_Log")
# A Warp worker ID and tick are assigned by the program, after planning.
_QUEUE = re.compile(
    r"(warp-motion|warp-dose|warp-ctf|tilts)/proc/tasks/"
    r"(?:logs/local-[0-9]+-gpu0\.exit|heartbeat/tick-[0-9]{12}|"
    r"running/local-[0-9]+-gpu0/(?:hostname|hb-[0-9]{12}))"
)


def _owned_log(path: Path, rel: Path, names: set[str]) -> bool:
    if rel.parent != Path("out") or not rel.name.endswith("_Log"):
        return False
    if "input/movie.mdoc" in names:
        return rel.name == "movie_Log"
    if _ARETOMO_LOG.fullmatch(os.fsencode(rel)):
        return True
    if "input/scene.mrc" not in names or path.is_symlink() or not path.is_dir():
        return False
    # MRC jobs create an empty motion log before the alignment log. A
    # neighboring folder with a similar suffix is not sufficient evidence.
    prefix = rel.name.removesuffix("_Log")
    motion = path / (prefix + "_MC_GL.csv")
    if regular(motion) and motion.stat().st_size == 0:
        return True
    # A retry after unlinking the motion file or after a failed rmdir.
    return not prefix.isprintable() or not prefix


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
        private = bool(
            ctx.plan.get("sta_workspace")
            and role.startswith("asset-")
            and path == directory / "sta-work" / ".products" / role
        )
        require(
            (private or role in names and path == directory / role) and regular(path),
            f"unexpected scientific product: {path}",
        )
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
        # The worker is finished. Publication rechecks these files against the
        # validated product digests at their final locations, inside the commit.
        if private:
            from . import sta_io

            sta_io.move(path, stage / role, product.hashes[role])
        else:
            path.rename(stage / role)
        ctx.receipts.pop(path.relative_to(directory).as_posix(), None)
        product.files[role] = stage / role
    sync_dir(directory)


def retire(directory: Path, plan: Record) -> None:
    """After worker verification, drop only named intermediates for this attempt."""
    transfer._owned(directory, plan["work_owner"]["work"])
    names = set(plan["working_files"])
    aretomo = ARETOMO_AUXILIARY <= names
    # The provisioned Warp queue assigns filenames at execution, as do the
    # delegated aligners. Only these operation-specific subtrees belong to
    # this attempt. Never follow links or remove other top-level work.
    private: set[str] = set()
    if plan.get("sta_workspace"):
        private = {"sta-work"}
    if "relion-run.json" in names:
        private = {"relion-work", "task"}
    if "warp-run.json" in names:
        key = plan.get("gpu", {}).get("profile")
        if key == "warp.tilt-ctf":
            private = {"seeds", "tilt"}
        elif key in ("warp.film", "warp.export"):
            private = {"movies", "prior", "proc"}
        elif key in (
            "warp.stack",
            "warp.level",
            "warp.aretomo3",
            "warp.etomo-patches",
            "warp.etomo-fiducials",
            "warp.tomogram",
        ):
            private = {"data", "proc", "prior"}
            if key == "warp.aretomo3":
                private.add("aretomo")
            if key in ("warp.etomo-patches", "warp.etomo-fiducials"):
                private.add("etomo")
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
            if rel.parts[0] in private:
                if (
                    regular(path)
                    or (rel.parts[0] == "sta-work" and path.is_symlink())
                    or (
                        "relion-run.json" in names
                        and path.is_symlink()
                        and re.fullmatch(r"task/ctf/images/v[0-9]{4}\.mrc", name)
                    )
                ):
                    transfer._remove(path)
                else:
                    require(
                        path.is_dir() and not path.is_symlink(),
                        f"preserve unexpected {'RELION' if 'relion-run.json' in names else 'Warp'} item {str(path)!r}",
                    )
                    visit(path)
                    if not any(path.iterdir()):
                        transfer._remove(path, empty_directory=True)
                continue
            if aretomo and _owned_log(path, rel, names):
                folders.add(rel)
                prefix = path.name.removesuffix("_Log")
                names.update(
                    f"{name}/{prefix}_{kind}_{table}.csv"
                    for kind, table in (
                        ("AT", "GL"),
                        ("AT", "LT"),
                        ("MC", "GL"),
                        ("MC", "LO"),
                    )
                )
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
