"""Command bindings for the scientific services. JSON is the default protocol."""

import argparse
from pathlib import Path

from . import profiles, requests, services
from .job_cli import Once

COMMANDS = {
    "native-result": "read a saved backend report with ordered inputs, QC and native file digests",
    "command": "render a typed native argument vector and input text without launching",
    "settings": "check types and resolve aliases in an offline native draft",
    "catalog": "find native options, aliases, defaults, dependencies and limits",
    "coverage": "inspect the evidence and limits for a pinned native setting",
    "qc-fields": "look up the units, source and meaning of a quality measurement",
    "recipe": "print a resolved recipe for an eligible request, including native controls",
    "replay": "recheck and execute a recorded recipe in its project",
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
        if name in ("settings", "command"):
            p.add_argument("request", type=Path, help="wedge.native-settings/1 JSON")
            continue
        if name in {"catalog", "coverage"}:
            from .backend_catalog import PACKAGES

            p.add_argument("--package", choices=sorted(PACKAGES), action=Once)
            p.add_argument("--tool", action=Once, help="command or verb, e.g. tilt")
            p.add_argument(
                "--option", action=Once, help="one exact name or alias without dashes"
            )
            p.add_argument(
                "--coverage",
                choices=[
                    "common",
                    "advanced",
                    "experimental",
                    "undocumented",
                    "excluded",
                ],
                action=Once,
            )
            p.add_argument(
                "--human",
                action="store_true",
                help="show a summary or one option in detail",
            )
            continue
        if name == "qc-fields":
            p.add_argument("--profile", action=Once, help="one exact profile key")
            p.add_argument("--field", action=Once, help="one exact quality field ID")
            p.add_argument(
                "--human", action="store_true", help="show readable definitions"
            )
            continue
        if name == "discover":
            p.add_argument("--profile", action=Once, help="one exact profile key")
        if name in {"schemas", "discover", "matrix"}:
            continue
        p.add_argument("root", type=Path, help="project directory")
        if name == "native-result":
            p.add_argument("revision")
            p.add_argument("series")
            p.add_argument("profile")
            p.add_argument(
                "--audit",
                action="store_true",
                help="also read and verify the native archive",
            )
            continue
        if name in ("recipe", "replay"):
            p.add_argument(
                "request",
                type=Path,
                help="science request JSON"
                if name == "recipe"
                else "backend recipe JSON",
            )
            if name == "replay":
                p.add_argument(
                    "--save", action="store_true", help="freeze jobs without launching"
                )
            continue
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
        case "native-result":
            from . import native_results

            return native_results.inspect(
                a.root, a.revision, a.series, a.profile, audit=a.audit
            ).model_dump(mode="json")
        case "command":
            from . import backend_command, backend_settings

            return backend_command.render(
                requests.read(a.request, backend_settings.Settings)
            ).model_dump(mode="json")
        case "settings":
            from . import backend_settings

            return backend_settings.validate(
                requests.read(a.request, backend_settings.Settings)
            ).model_dump(mode="json")
        case "catalog":
            from . import backend_catalog

            data = backend_catalog.discover(
                a.package, tool=a.tool, option=a.option, coverage=a.coverage
            )
            return backend_catalog.help_text(data) if a.human else data
        case "coverage":
            from . import backend_coverage

            report = backend_coverage.discover(
                a.package, tool=a.tool, option=a.option, coverage=a.coverage
            )
            return (
                backend_coverage.help_text(report)
                if a.human
                else report.model_dump(mode="json")
            )
        case "qc-fields":
            from . import backend_quality

            fields = backend_quality.discover(a.profile, field=a.field)
            return (
                backend_quality.help_text(fields)
                if a.human
                else fields.model_dump(mode="json")
            )
        case "recipe":
            from . import backend_recipe

            return backend_recipe.prepare(
                a.root, requests.read(a.request, requests.Request)
            ).model_dump(mode="json")
        case "replay":
            from . import backend_recipe

            response = backend_recipe.replay(
                a.root, requests.read(a.request, backend_recipe.Recipe), save=a.save
            )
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
