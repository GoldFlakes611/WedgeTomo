"""Thin CLI for a private local master."""

import argparse
from pathlib import Path

from . import master
from .local_queue import Limits
from .storage import Record


def add(parent: argparse.ArgumentParser) -> None:
    actions = parent.add_subparsers(dest="action", required=True)
    start = actions.add_parser(
        "start", help="enroll a project in schema 4 and start its local master"
    )
    start.add_argument("root", type=Path)
    start.add_argument("--max-tasks", type=int, default=1)
    start.add_argument("--cpus", type=int, default=1)
    start.add_argument("--memory-mib", type=int, default=1024)
    start.add_argument(
        "--gpus",
        type=int,
        default=0,
        choices=(0, 1),
        help="maximum local physical GPUs, one task per device",
    )
    start.add_argument("--paused", action="store_true")
    queue = actions.add_parser(
        "enqueue", help="queue saved jobs and return durable tickets"
    )
    queue.add_argument("root", type=Path)
    queue.add_argument("numbers", nargs="+", type=int)
    queue.add_argument("--memory-mib", type=int, default=256, help="per task")
    queue.add_argument("--retry", action="store_true")
    for action, description in {
        "status": "show health, limits and tickets",
        "pause": "hold new launches",
        "resume": "allow new launches",
        "drain": "pause and report outstanding work",
    }.items():
        actions.add_parser(action, help=description)
    stop = actions.add_parser(
        "stop", help="stop after active tasks, retaining queued requests"
    )
    group = stop.add_mutually_exclusive_group()
    group.add_argument(
        "--now",
        action="store_true",
        help="leave Slurm allocations running and finish any local work before exiting",
    )
    group.add_argument(
        "--cancel",
        action="store_true",
        help="record cancellation of all outstanding work and monitor to termination",
    )


def dispatch(args: argparse.Namespace) -> Record:
    if args.action == "start":
        return master.start(
            args.home,
            args.root,
            Limits(
                max_tasks=args.max_tasks,
                cpus=args.cpus,
                memory_mib=args.memory_mib,
                gpus=args.gpus,
            ),
            args.paused,
        )
    if args.action == "enqueue":
        return master.request(
            args.home,
            master.Command(
                action="enqueue",
                project=str(args.root.resolve()),
                numbers=args.numbers,
                memory_mib=args.memory_mib,
                retry=args.retry,
            ),
        )
    action = args.action
    if action == "stop":
        action = "detach" if args.now else "cancel_stop" if args.cancel else "stop"
    return master.request(args.home, master.Command(action=action))
