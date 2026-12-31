"""Run tutorial steps via the installed WedgeTomo CLI or the same Python services."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from wedgetomo import jobs, operations, sta_jobs, storage
from wedgetomo.geometry import require
from wedgetomo.recipes import Recipe

Builder = Callable[[Path, str, dict[str, str]], Recipe]


def options(parser: argparse.ArgumentParser, group: str) -> None:
    parser.add_argument("--group", default=group, help="project job folder prefix")
    parser.add_argument("--interface", choices=["python", "cli"], default="python")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="require identical Python and CLI plans before launching",
    )
    parser.add_argument("--through", metavar="STEP", help="finish at this job boundary")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--execute", action="store_true", help="run remaining steps in order"
    )
    mode.add_argument("--one", action="store_true", help="run one pending job and stop")


def cli(root: Path, recipe: Recipe, output: str | None = None) -> storage.Record:
    with TemporaryDirectory(prefix="wedge-recipe-") as directory:
        path = Path(directory) / "step.json"
        path.write_text(recipe.model_dump_json(indent=2))
        command = ["wedge", "sta", "run" if output else "preview", str(root), str(path)]
        if output:
            command.extend(["--output", output])
        result = subprocess.run(command, stdout=subprocess.PIPE, text=True)
        if result.returncode:
            raise ValueError(
                f"{output or 'preview'} exited {result.returncode} {result.stdout}"
            )
        data: storage.Record = json.loads(result.stdout)
        return data


def preview(
    root: Path, recipe: Recipe, interface: str, compare: bool
) -> storage.Record:
    if compare:
        native = sta_jobs.preview(root, recipe)
        shell = cli(root, recipe)
        require(
            json.loads(storage.encode(native)) == shell,
            "Python and CLI previews disagree",
        )
        return shell if interface == "cli" else native
    return cli(root, recipe) if interface == "cli" else sta_jobs.preview(root, recipe)


def existing(root: Path, item: storage.Record, recipe: Recipe) -> str:
    job = item["id"]
    with storage.transaction(root, reading=True) as db:
        require(
            jobs.get(db, job) == recipe,
            f"job {job} has different inputs or settings, check the branch or choose a new --group",
        )
    require(
        item["state"] == "succeeded" and item["revision"],
        f"job {job} is {item['state']}, inspect it before resuming",
    )
    return str(item["revision"])


def report(**values: object) -> None:
    print(json.dumps(values, allow_nan=False), flush=True)


def play(
    root: Path,
    steps: Sequence[str],
    build: Builder,
    seeds: dict[str, str],
    args: argparse.Namespace,
    *,
    review: Callable[[Path, str, Recipe], None] | None = None,
) -> dict[str, str]:
    """Only a successful, identically pinned project job can satisfy a step."""
    root = root.resolve(strict=True)
    require(
        re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", args.group), "invalid group name"
    )
    require(
        not args.through or args.through in steps,
        f"choose a step in {', '.join(steps)}",
    )
    require(len(set(steps)) == len(steps), "duplicate recipe step")
    saved = {row["folder"]: row for row in operations.listing(root) if row["folder"]}
    revisions = dict(seeds)
    for step in steps:
        recipe = build(root, step, revisions)
        folder = f"{args.group}/{step}"
        if folder in saved:
            prior = saved[folder]
            revision = existing(root, prior, recipe)
            report(step=step, event="reused", job=prior["id"], revision=revision)
        else:
            if review:
                review(root, step, recipe)
            plan = preview(root, recipe, args.interface, args.compare)
            if not (args.execute or args.one):
                report(
                    step=step,
                    event="preview",
                    recipe=recipe.model_dump(mode="json"),
                    plan=plan,
                )
                break
            details = plan["product"]["metadata"]["preview"]
            require(
                not details.get("blocked"), f"{step} blocked {details.get('blocked')}"
            )
            report(
                step=step,
                event="start",
                folder=folder,
                pins=recipe.pins,
                interface=args.interface,
                compared=args.compare,
                commands=plan["commands"],
                storage=plan["storage"],
            )
            result = (
                cli(root, recipe, folder)
                if args.interface == "cli"
                else sta_jobs.submit(root, recipe, output=folder)
            )
            require(
                result.get("state") == "succeeded" and result.get("revision"),
                f"{step} failed {result}",
            )
            revision = str(result["revision"])
            report(step=step, event="published", job=result["job"], revision=revision)
        revisions[step] = revision
        if step == args.through or (args.one and folder not in saved):
            break
    return revisions
