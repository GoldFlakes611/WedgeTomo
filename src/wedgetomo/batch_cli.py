"""Thin command adapter for a project batch, with read-only offline inspection."""

import argparse
from pathlib import Path

from . import batches, master, placement, subsets
from .bundle import parse_json
from .lane import Batch


def add(parent: argparse.ArgumentParser) -> None:
    actions = parent.add_subparsers(dest="action", required=True)
    for action, help_text in {
        "preview": "check a batch definition and saved inputs without submission",
        "submit": "reserve existing project jobs and request Slurm submission",
        "list": "list this project's scheduled batches",
        "status": "show series and submission identities, counts and last observations",
        "cancel": "durably request cancellation of a batch or an individual job",
        "snapshot": "pin completed results by revision, even during execution",
        "inspect": "verify the files and membership of a frozen snapshot",
        "export": "copy a checked snapshot to a fresh external directory",
        "consume": "create checksum jobs pinned to the snapshot, without dispatch",
        "retry": "submit only confirmed unsuccessful tasks with compatible inputs",
        "recheck": "check original Slurm evidence again without resubmission",
    }.items():
        command = actions.add_parser(action, help=help_text)
        command.add_argument("root", type=Path)
        if action in ("preview", "submit"):
            command.add_argument("file", type=Path, help="batch request JSON")
        elif action in ("inspect", "consume", "export"):
            command.add_argument("snapshot", help="frozen snapshot ID")
            if action == "export":
                command.add_argument("destination", type=Path)
        elif action != "list":
            command.add_argument("batch", help="batch ID")
        if action == "preview":
            command.add_argument(
                "--live", action="store_true", help="also check actual lab node limits"
            )
        if action == "snapshot":
            command.add_argument(
                "--jobs", nargs="+", type=int, help="default to all validated successes"
            )
        if action == "retry":
            command.add_argument(
                "--resources",
                type=Path,
                help="resource request JSON for remaining tasks",
            )
            command.add_argument("--dry-run", action="store_true")
        if action == "status":
            command.add_argument(
                "--history",
                action="store_true",
                help="include past attempts and receipts",
            )
        if action == "cancel":
            command.add_argument(
                "--job", type=int, help="only the specified project job"
            )


def dispatch(args: argparse.Namespace) -> object:
    root = args.root.resolve(strict=True)
    action = args.action
    if action == "list":
        return batches.listing(root)
    if action == "status":
        return batches.status(root, args.batch, history=args.history)
    if action == "inspect":
        return subsets.inspect(root, args.snapshot)
    if action == "export":
        return subsets.export(root, args.snapshot, args.destination)
    if action == "snapshot":
        command = master.Command(
            action="snapshot",
            project=str(root),
            batch=args.batch,
            numbers=args.jobs or [],
        )
    elif action == "consume":
        command = master.Command(
            action="consume", project=str(root), batch=args.snapshot
        )
    elif action == "retry":
        spec = subsets.retry(
            root, args.batch, placement.read(args.resources) if args.resources else None
        )
        preview = batches.inspect(root, spec)
        if args.dry_run:
            return preview
        command = master.Command(
            action="submit",
            project=str(root),
            spec=spec,
            expected=preview["digest"],
            batch=args.batch,
        )
    elif action in ("submit", "preview"):
        spec = Batch.model_validate(parse_json(args.file.read_text(encoding="utf-8")))
        preview = batches.inspect(root, spec, live=action == "preview" and args.live)
        if action == "preview":
            return preview
        command = master.Command(
            action="submit", project=str(root), spec=spec, expected=preview["digest"]
        )
    elif action == "cancel":
        command = master.Command(
            action="batch_cancel",
            project=str(root),
            batch=args.batch,
            numbers=[] if args.job is None else [args.job],
        )
    else:
        command = master.Command(action="recheck", project=str(root), batch=args.batch)
    return master.request(args.home, command)
