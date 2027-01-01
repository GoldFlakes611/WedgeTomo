"""CLI bindings for the offline detector service."""

import argparse
import sys
from pathlib import Path

from . import detector


def add(parent: argparse.ArgumentParser) -> None:
    actions = parent.add_subparsers(dest="action", required=True)
    actions.add_parser("schema", help="show the detector request schema")
    for action, help_text in (
        ("preview", "read headers and estimate space, without decoding pixels"),
        ("inspect", "validate all samples and report section or group evidence"),
        ("render", "write a new, uncalibrated MRC count stack from Falcon events"),
    ):
        command = actions.add_parser(action, help=help_text)
        command.add_argument("file", type=Path, help="wedge.detector/1 JSON")
        command.add_argument(
            "--assets", type=Path, help="default is the request directory"
        )
        command.add_argument(
            "--scratch", type=Path, help="existing directory for temporary event groups"
        )
        if action != "inspect":
            command.add_argument(
                "--output",
                type=Path,
                required=action == "render",
                help="new count stack, also selects the scratch directory",
            )
        if action != "preview":
            command.add_argument(
                "--progress",
                action="store_true",
                help="emit completed plane or group counts on stderr",
            )


def dispatch(args: argparse.Namespace) -> object:
    if args.action == "schema":
        return detector.Request.model_json_schema()
    spec = detector.load(args.file)
    root = args.assets or args.file.parent
    if args.action == "preview":
        return detector.preview(
            spec, root, output=args.output, scratch=args.scratch
        ).model_dump(mode="json")

    def notify(value: detector.Progress) -> None:
        print(value.model_dump_json(), file=sys.stderr, flush=True)

    return detector.inspect(
        spec,
        root,
        output=getattr(args, "output", None),
        scratch=args.scratch,
        progress=notify if args.progress else None,
    ).model_dump(mode="json")
