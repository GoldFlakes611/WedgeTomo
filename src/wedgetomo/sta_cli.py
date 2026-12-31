"""Thin CLI over the same STA recipes and project transactions as Python."""

import argparse
from pathlib import Path

from . import requests, sta_jobs, sta_options
from .recipes import Recipe


def add(parser: argparse.ArgumentParser) -> None:
    group = parser.add_subparsers(dest="action", required=True)
    options = group.add_parser("options")
    options.add_argument("--tool")
    options.add_argument("--name")
    options.add_argument("--mpi", action="store_true")
    options.add_argument("--mode", choices=("new", "resume"), default="new")
    render = group.add_parser("render")
    render.add_argument("options", type=Path)
    for action in ("preview", "save", "run"):
        command = group.add_parser(action)
        command.add_argument("root", type=Path)
        command.add_argument("recipe", type=Path)
        if action != "preview":
            command.add_argument("--output")
    check = group.add_parser("inspect")
    check.add_argument("root", type=Path)
    check.add_argument("revision")
    check.add_argument("--series")
    cleanup = group.add_parser("cleanup")
    cleanup.add_argument("root", type=Path)
    cleanup.add_argument("revision")
    cleanup.add_argument("--file", action="append", dest="names")
    cleanup.add_argument("--confirm", help="digest from the preview of these files")
    view = group.add_parser("views")
    view.add_argument("root", type=Path)
    view.add_argument("revision")
    view.add_argument("destination", type=Path)
    view.add_argument("--file", action="append", dest="names")
    view.add_argument("--z", action="append", type=int)
    view.add_argument("--thickness", type=int, default=1)
    view.add_argument("--tile", type=int, default=240)
    view.add_argument("--columns", type=int, default=5)
    export = group.add_parser("export")
    export.add_argument("root", type=Path)
    export.add_argument("revision")
    export.add_argument("destination", type=Path)
    export.add_argument("--file", action="append", dest="names")
    for action in ("particles", "trace"):
        command = group.add_parser(action)
        command.add_argument("root", type=Path)
        command.add_argument("revision")
        if action == "trace":
            command.add_argument("id")


def dispatch(a: argparse.Namespace) -> object:
    if a.action == "options":
        return sta_options.discover(a.tool, name=a.name, mpi=a.mpi, mode=a.mode)
    if a.action == "render":
        cfg = requests.read(a.options, sta_options.Options)
        return {
            "program": sta_options.executable(cfg.tool, cfg.mpi),
            "arguments": cfg.arguments(),
            "launch": False,
        }
    if a.action == "inspect":
        return sta_jobs.inspect(a.root, a.revision, a.series).model_dump(mode="json")
    if a.action == "cleanup":
        from . import sta_cleanup

        return sta_cleanup.cleanup(a.root, a.revision, names=a.names, confirm=a.confirm)
    if a.action == "views":
        from . import sta_views

        return sta_views.render(
            a.root,
            a.revision,
            a.destination,
            names=a.names,
            z=a.z,
            thickness=a.thickness,
            tile=a.tile,
            columns=a.columns,
        )
    if a.action == "export":
        from . import sta_files

        return sta_files.export(a.root, a.revision, a.destination, a.names)
    if a.action in ("particles", "trace"):
        from . import sta_particles

        if a.action == "trace":
            return sta_particles.load(a.root, a.revision).trace(a.id)
        return sta_particles.export(a.root, a.revision)
    c = requests.read(a.recipe, Recipe)
    if a.action == "preview":
        return sta_jobs.preview(a.root, c)
    return sta_jobs.submit(a.root, c, save=a.action == "save", output=a.output)
