"""Command surface for standalone metadata and explicit project transfers."""

import argparse
from pathlib import Path

from . import metadata, snapshot


def add(parent: argparse.ArgumentParser) -> None:
    actions = parent.add_subparsers(dest="action", required=True)
    rec = actions.add_parser(
        "reconstruction",
        help="resolve a volume and exposure history from one project revision",
    )
    rec.add_argument("root", type=Path)
    rec.add_argument("--revision", required=True)
    rec.add_argument("--series", required=True)
    rec.add_argument(
        "--operation", help="producer when multiple reconstructions are available"
    )
    rec.add_argument("--branch", help="exact density branch, required for split output")
    rec.add_argument("--dose", choices=("start", "midpoint", "end"), default="end")
    rec.add_argument(
        "--consumer",
        choices=("pytom", "relion"),
        help="generate native metadata without processing images",
    )
    rec.add_argument(
        "--output", type=Path, help="write consumer metadata to this new directory"
    )
    fields = actions.add_parser("fields", help="search the scientific field dictionary")
    fields.add_argument("text", nargs="?", default="")
    fields.add_argument("--group")
    fields.add_argument(
        "--markdown", action="store_true", help="print the complete reference"
    )
    for action in ("field", "evaluate"):
        query = actions.add_parser(
            action, help="read a field or evaluate a named model offline"
        )
        query.add_argument(
            "path", type=Path, help="job snapshot or project directory with --revision"
        )
        query.add_argument("--revision", help="use this immutable project revision")
        query.add_argument("--series", required=True)
        query.add_argument("--sha256", help="optional digest of the whole snapshot")
        query.add_argument("--model", required=action == "evaluate")
        if action == "field":
            query.add_argument("key", help="field name from metadata fields")
            query.add_argument("--view", help="view ID for a per-exposure field")
        else:
            query.add_argument(
                "--at",
                type=float,
                nargs="+",
                required=True,
                help="coordinates in model order and units",
            )
            query.add_argument("--inverse", action="store_true")
    imp = actions.add_parser(
        "import",
        help="create a new validated revision, retaining the source identities",
    )
    imp.add_argument("file", type=Path)
    imp.add_argument("--project", type=Path, required=True)
    imp.add_argument(
        "--assets", type=Path, help="copy verified files below the specified asset root"
    )
    imp.add_argument(
        "--relink", type=Path, help="use explicit file links relative to --assets"
    )
    imp.add_argument("--relink-sha256", help="expected digest of the link document")
    imp.add_argument("--sha256", help="trusted outer SHA-256")
    imp.add_argument("--preview", action="store_true")
    links = actions.add_parser(
        "links", help="list file roles, digests and editable relative paths"
    )
    links.add_argument("file", type=Path)
    links.add_argument("--sha256", help="trusted outer SHA-256")
    for source in (imp, links):
        source.add_argument(
            "--source-format",
            choices=("wtmd", "json"),
            default="wtmd",
            help="original job snapshot or complete JSON export",
        )
    for name in ("migrate", "recover", "project"):
        cmd = actions.add_parser(name)
        cmd.add_argument("root", type=Path)
        if name == "migrate":
            cmd.add_argument("--preview", action="store_true")
            cmd.add_argument(
                "--sta",
                action="store_true",
                help="enable Stage 7 writers on a restored copy",
            )
            cmd.add_argument(
                "--models",
                action="store_true",
                help="enable Stage 5 records, requiring 0.5.0 or newer to reopen",
            )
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
    if a.action == "reconstruction":
        from . import consumer_metadata, inspection

        if a.output and not a.consumer:
            raise ValueError("--output needs --consumer")
        result = inspection.reconstruction(
            a.root,
            a.revision,
            a.series,
            operation=a.operation,
            branch=a.branch,
            convention=a.dose,
        )
        if a.consumer:
            inputs = consumer_metadata.generate(result, a.consumer)
            if a.output:
                inputs.write(a.output)
            return inputs.model_dump(mode="json")
        return result.model_dump(mode="json")
    if a.action == "fields":
        from . import dictionary

        if a.markdown:
            if a.text or a.group:
                raise ValueError("the Markdown reference includes every group")
            return dictionary.markdown()
        return dictionary.search(a.text, group=a.group).model_dump(mode="json")
    if a.action in ("field", "evaluate"):
        from . import inspection

        if a.action == "field":
            return inspection.field(
                a.path,
                a.series,
                a.key,
                view=a.view,
                model_id=a.model,
                revision=a.revision,
                expected=a.sha256,
            ).model_dump(mode="json")
        return inspection.evaluate(
            a.path,
            a.series,
            a.model,
            tuple(a.at),
            inverse=a.inverse,
            revision=a.revision,
            expected=a.sha256,
        ).model_dump(mode="json")
    if a.action == "links":
        from .transfer import links

        return links(
            a.file, expected=a.sha256, source_format=a.source_format
        ).model_dump(mode="json")
    if a.action == "import":
        from .transfer import ingest

        return ingest(
            a.project,
            a.file,
            assets=a.assets,
            relink=a.relink,
            relink_sha256=a.relink_sha256,
            expected=a.sha256,
            preview=a.preview,
            source_format=a.source_format,
        )
    if a.action == "migrate":
        return metadata.migrate(a.root, preview=a.preview, models=a.models, sta=a.sta)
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
