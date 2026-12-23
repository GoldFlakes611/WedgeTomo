"""Command bindings for the scientific services. JSON is the default protocol."""

import argparse
from pathlib import Path

from . import profiles, requests, services
from .job_cli import Once

COMMANDS = {
    "discover": "inspect profiles, builds, parameters and readiness",
    "schemas": "print JSON schemas for requests, results and settings",
    "matrix": "print the profile matrix in Markdown",
    "preview": "resolve inputs and settings without writing or launching",
    "execute": "freeze the exact preview and run eligible members",
    "compare": "compare like-for-like measurements on two revisions",
    "select": "publish a version of a named alignment selection",
    "status": "inspect a scientific batch and its per-series attempts",
    "submission": "export a batch's immutable request and frozen bindings",
    "lineage": "follow all project input roles of a published revision",
    "resume": "run unstarted members and publish available results",
    "retry": "retry named failed, interrupted, cancelled or blocked members",
    "cancel": "cancel outstanding members",
    "reconcile": "resolve an abandoned attempt without resubmission",
    "logs": "read the saved log for one series and attempt",
}


def add(parent: argparse.ArgumentParser) -> None:
    actions = parent.add_subparsers(dest="action", required=True)
    for name, description in COMMANDS.items():
        p = actions.add_parser(name, help=description, description=description)
        if name == "discover":
            p.add_argument("--profile", action=Once, help="one exact profile key")
        if name in {"schemas", "discover", "matrix"}:
            continue
        p.add_argument("root", type=Path, help="project directory")
        if name in {"execute", "preview", "select"}:
            p.add_argument("request", type=Path, help="versioned JSON request")
            if name == "execute":
                p.add_argument(
                    "--expect", required=True, action=Once, help="preview receipt"
                )
                p.add_argument(
                    "--save", action="store_true", help="freeze jobs without launching"
                )
        elif name == "compare":
            for key in ("series", "left", "right"):
                p.add_argument(key)
        elif name == "lineage":
            p.add_argument("revision")
        else:
            p.add_argument("batch", help="scientific batch ID")
            if name in ("logs", "reconcile"):
                p.add_argument("series")
            if name == "logs":
                p.add_argument("--number", type=int, action=Once)
        if name in ("execute", "retry", "cancel"):
            p.add_argument(
                "--only",
                action="append",
                required=name == "retry",
                metavar="SERIES",
                help="explicit series ID, repeat for multiple members",
            )
        if name not in ("submission", "lineage", "select"):
            p.add_argument(
                "--human", action="store_true", help="compact summary instead of JSON"
            )


def dispatch(a: argparse.Namespace) -> object:
    response: requests.Preview | requests.Compared | requests.Result
    match a.action:
        case "discover":
            return services.discover(a.profile)
        case "schemas":
            return requests.schemas()
        case "matrix":
            return profiles.matrix()
        case "preview":
            response = services.preview(
                a.root, requests.read(a.request, requests.Request)
            )
        case "execute":
            response = services.execute(
                a.root,
                requests.read(a.request, requests.Request),
                expected=a.expect,
                only=a.only,
                save=a.save,
            )
        case "compare":
            response = services.compare(a.root, a.series, a.left, a.right)
        case "select":
            return services.select(a.root, requests.read(a.request, requests.Selection))
        case "submission":
            return services.submission(a.root, a.batch)
        case "lineage":
            return services.lineage(a.root, a.revision)
        case "status":
            response = services.status(a.root, a.batch)
        case "resume":
            response = services.resume(a.root, a.batch)
        case "retry":
            response = services.retry(a.root, a.batch, a.only)
        case "cancel":
            response = services.cancel(a.root, a.batch, a.only)
        case "logs":
            return services.logs(a.root, a.batch, a.series, a.number)
        case "reconcile":
            response = services.reconcile(a.root, a.batch, a.series)
        case _:
            raise ValueError("unknown scientific service")
    return response.model_dump(mode="json")
