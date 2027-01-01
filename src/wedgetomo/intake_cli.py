"""CLI bindings for explicit exposure ledgers."""

import argparse
from pathlib import Path

from . import entry, intake, snapshot


def add(parent: argparse.ArgumentParser) -> None:
    commands = parent.add_subparsers(dest="action", required=True)
    commands.add_parser("schema", help="print the input document schema")
    export = commands.add_parser(
        "export",
        help="restore an original entry and partners without conversion",
    )
    export.add_argument("snapshot", type=Path)
    export.add_argument("destination", type=Path)
    export.add_argument("--assets", type=Path, required=True)
    export.add_argument("--series")
    export.add_argument("--sha256")
    export.add_argument(
        "--preview", action="store_true", help="estimate space without writing"
    )
    check = commands.add_parser(
        "inspect", help="verify an entry without creating a project"
    )
    check.add_argument("file", type=Path)
    check.add_argument("--assets", type=Path)
    for mode in ("preview", "execute"):
        cmd = commands.add_parser(mode)
        cmd.add_argument("project", type=Path)
        cmd.add_argument("file", type=Path)
        cmd.add_argument(
            "--previous",
            help="local revision of the earlier intake when a package changes",
        )
        cmd.add_argument(
            "--assets",
            type=Path,
            help="asset directory, default is the document directory",
        )
        if mode == "execute":
            cmd.add_argument(
                "--expect", required=True, help="receipt from a matching preview"
            )
            cmd.add_argument("--save", action="store_true", help="save without running")


def dispatch(a: argparse.Namespace) -> object:
    if a.action == "schema":
        return entry.Request.model_json_schema()
    if a.action == "export":
        data = snapshot.read(a.snapshot, expected=a.sha256)
        return intake.export_native(
            data, a.assets, a.destination, series=a.series, preview=a.preview
        )
    if a.action == "inspect":
        return intake.inspect(a.file, assets=a.assets).model_dump(mode="json")
    if a.action == "preview":
        return intake.preview(a.project, a.file, assets=a.assets, previous=a.previous)
    return intake.ingest(
        a.project,
        a.file,
        expected=a.expect,
        assets=a.assets,
        previous=a.previous,
        save=a.save,
    )
