"""Direct adapters. Freeze exact argv and program identity before launch."""

from pathlib import Path

from . import alignment, diagnostics
from .execution import Execution, Product
from .geometry import read_mrc, require
from .jobs import Config
from .provenance import alignment_input, seal
from .readers import controls, volume_path
from .series import source_data
from .storage import Record, transaction, verified


def plan(root: Path, c: Config) -> Record:
    if c.input is None:
        raise ValueError("connect an input revision first")
    with transaction(root) as db:
        if c.kind == "align":
            commands = alignment.COMMANDS
            b, _ = source_data(root, db, c.input)
        else:
            _, b, _, _ = alignment_input(root, db, c.input)
            commands = [controls(c.kind, [v.row() for v in b.selected()])[0]]
    software = {argv[0]: diagnostics.executable(argv[0]) for argv in commands}
    return {
        "commands": [[software[argv[0]]["path"], *argv[1:]] for argv in commands],
        "software": software,
        "outputs": [["tracks.fid"], list(alignment.FIT_FILES), ["aligned.mrc"]]
        if c.kind == "align"
        else [[volume_path(c.kind)]],
        "ordered_ids": list(b.selection),
        "frame": b.frame,
        "pixel_A": b.pixel_A,
        "history": list(b.history)
        if c.kind == "align"
        else [*b.history, "global_translation"],
    }


def stage_reconstruction(ctx: Execution, c: Config) -> None:
    from .reconstruction import stage

    if c.input is None or c.kind not in ("imod", "relion"):
        raise ValueError("scheduled reader needs a pinned alignment")
    with transaction(ctx.root, reading=True) as db:
        row, b, _, _ = alignment_input(ctx.root, db, c.input)
        solution = alignment.Solution.model_validate_json(row["metadata"])
        source = verified(ctx.root, db, c.input, "aligned.mrc")
    stage(ctx, c.kind, b, solution, source)


def execute(
    ctx: Execution, c: Config, *, interval: tuple[int, int] | None = None
) -> Product:
    if c.input is None:
        raise ValueError("missing input")
    with transaction(ctx.root) as db:
        if c.kind == "align":
            b, raw = source_data(ctx.root, db, c.input)
        else:
            row, b, _, _ = alignment_input(ctx.root, db, c.input)
            solution = alignment.Solution.model_validate_json(row["metadata"])
            stack = verified(ctx.root, db, c.input, "aligned.mrc")
    if c.kind == "align":
        product = alignment.align(ctx, c.input, b, b.verify(raw))
    else:
        pixels = read_mrc(stack, (31, 160, 160), native="aligned")
        solution.verify(b, row["parent"], pixels)
        from .reconstruction import reconstruct

        product = reconstruct(
            ctx, c.kind, c.input, b, solution, stack, interval=interval
        )
    for name, program in ctx.plan["software"].items():
        require(
            diagnostics.executable(name) == program, "executable changed during run"
        )
    seal(ctx, product)
    return product
