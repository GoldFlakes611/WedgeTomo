"""Command surface for standalone metadata and explicit project transfers."""

import argparse
from pathlib import Path

from . import metadata, snapshot


def add(parent: argparse.ArgumentParser) -> None:
    actions = parent.add_subparsers(dest="action", required=True)
    imp = actions.add_parser(
        "import",
        help="create a new validated revision, retaining the source identities",
    )
    imp.add_argument("file", type=Path)
    imp.add_argument("--project", type=Path, required=True)
    imp.add_argument(
        "--assets", type=Path, help="copy verified files below the specified asset root"
    )
    imp.add_argument("--sha256", help="trusted outer SHA-256")
    imp.add_argument("--preview", action="store_true")
    for name in ("migrate", "recover", "project"):
        cmd = actions.add_parser(name)
        cmd.add_argument("root", type=Path)
        if name == "migrate":
            cmd.add_argument("--preview", action="store_true")
        if name == "project":
            cmd.add_argument("--revision")
            cmd.add_argument("--series")
    for name, text in {
        "inspect": "show provenance and included series, optionally read just one member",
        "validate": "check every scientific record, block and optional external digest",
        "export": "export typed records and lossless base64 arrays as JSON",
    }.items():
        cmd = actions.add_parser(name, help=text)
        cmd.add_argument("file", type=Path)
        cmd.add_argument("--sha256", help="trusted SHA-256 of the entire snapshot")
        cmd.add_argument("--json", action="store_true", required=name == "export")
        if name == "inspect":
            cmd.add_argument("--series", help="load only this series and its blocks")
        if name != "export":
            cmd.add_argument(
                "--assets", type=Path, help="verify assets under this directory"
            )


def dispatch(a: argparse.Namespace) -> object:
    if a.action == "import":
        from .transfer import ingest

        return ingest(
            a.project, a.file, assets=a.assets, expected=a.sha256, preview=a.preview
        )
    if a.action == "migrate":
        return metadata.migrate(a.root, preview=a.preview)
    if a.action == "recover":
        return metadata.inspect(a.root, recover=True)
    if a.action == "project":
        if a.series and not a.revision:
            raise ValueError("--series requires an exact revision")
        return metadata.inspect(a.root, a.revision, a.series)
    if a.action == "export":
        return snapshot.read(a.file, expected=a.sha256).export()
    return snapshot.describe(
        a.file, assets=a.assets, expected=a.sha256, series=getattr(a, "series", None)
    )
