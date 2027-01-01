"""Human and JSON command interfaces. Scientific and persistence services have no CLI dependency."""

import argparse
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

from . import (
    __version__,
    batch_cli,
    detector_cli,
    diagnostics,
    intake_cli,
    job_cli,
    master_cli,
    metadata_cli,
    operations,
    projects,
    science_cli,
    series,
    terminal,
)


class Parser(argparse.ArgumentParser):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.allow_abbrev = False


def parser() -> argparse.ArgumentParser:
    p = Parser(
        prog="wedge",
        description="WedgeTomo local projects • CPU processing and measured-data imports",
    )
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument(
        "--home",
        type=Path,
        default=Path(os.environ.get("WEDGE_HOME", Path.home() / ".wedgetomo")),
        help="personal registry directory",
    )
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "doctor", help="report dependencies and native versions"
    ).add_argument(
        "--measured",
        action="store_true",
        help="include the measured IMOD patch tracking programs",
    )
    detector_cli.add(
        commands.add_parser(
            "detector",
            help="inspect detector pixels and render uncalibrated Falcon counts",
        )
    )
    intake_cli.add(
        commands.add_parser(
            "intake", help="import exposure ledgers and verified detector pixels"
        )
    )
    from . import sta_cli

    sta_cli.add(
        commands.add_parser("sta", help="inspect and run subtomogram averaging jobs")
    )
    science_cli.add(
        commands.add_parser(
            "science", help="preview and run per-series scientific jobs"
        )
    )
    metadata_cli.add(
        commands.add_parser(
            "metadata", help="read and transfer scientific job snapshots"
        )
    )
    measured = commands.add_parser(
        "inspect-measured", help="validate measured v1 JSON without importing"
    )
    measured.add_argument("record", type=Path)
    measured.add_argument(
        "--assets", type=Path, help="also verify referenced files below this root"
    )
    measured.add_argument("--sha256", help="expected digest of the original record")
    commands.add_parser(
        "plan-resources",
        help="preview local, fixed or array capacity without submitting",
    ).add_argument("request", type=Path, help="resource request JSON")
    batch_cli.add(
        commands.add_parser("batch", help="plan, submit and monitor lab Slurm work")
    )
    master_cli.add(
        commands.add_parser("master", help="manage a private local CPU queue")
    )
    project = commands.add_parser(
        "project", help="manage projects and sealed transfers"
    ).add_subparsers(dest="action", required=True)
    project.add_parser("list", help="list personal registrations")
    project.add_parser("detach", help="forget registration only").add_argument(
        "identity"
    )
    for name in ("create", "register", "open", "backup", "restore"):
        sub = project.add_parser(name)
        sub.add_argument(
            "root",
            type=Path,
            help="project directory" if name != "restore" else "sealed snapshot",
        )
        if name == "create":
            sub.add_argument("--name")
        if name in ("backup", "restore"):
            sub.add_argument("destination", type=Path, help="new directory")
            sub.add_argument(
                "--preview",
                action="store_true",
                help="estimate destination storage without copying",
            )
    imp = commands.add_parser("import", help="import prepared P1 bundle")
    imp.add_argument("root", type=Path)
    imp.add_argument("bundle", type=Path)
    imp.add_argument(
        "--track-source",
        action="store_true",
        help="also audit absolute external originals",
    )
    rev = commands.add_parser(
        "revisions", help="list immutable revisions or inspect one"
    )
    rev.add_argument("root", type=Path)
    rev.add_argument("revision", nargs="?")
    support = commands.add_parser(
        "compatibility", help="show CPU paths or inspect an input's eligibility"
    )
    job_cli.project_options(support)
    support.add_argument(
        "--input", action=job_cli.Once, help="revision, job number or folder"
    )
    support.add_argument(
        "--operation",
        action=job_cli.Once,
        help="filter a specific input by intended operation",
    )
    job_cli.add(
        commands.add_parser("job", help="configure, run and inspect local jobs")
    )
    pair = commands.add_parser(
        "compare", help="re-measure IMOD and RELION revisions with the same alignment"
    )
    pair.add_argument("root", type=Path)
    pair.add_argument("imod", help="IMOD job number, folder, JOB@N or revision ID")
    pair.add_argument("relion", help="RELION job number, folder, JOB@N or revision ID")
    return p


def dispatch(a: argparse.Namespace) -> object:
    if a.command == "sta":
        from . import sta_cli

        return sta_cli.dispatch(a)
    if a.command == "detector":
        return detector_cli.dispatch(a)
    if a.command == "intake":
        return intake_cli.dispatch(a)
    if a.command == "science":
        return science_cli.dispatch(a)
    if a.command == "metadata":
        return metadata_cli.dispatch(a)
    if a.command == "batch":
        return batch_cli.dispatch(a)
    if a.command == "master":
        return master_cli.dispatch(a)
    if a.command == "plan-resources":
        from . import placement

        return placement.preview(placement.read(a.request)).model_dump()
    if a.command == "compatibility":
        if a.operation and not a.input:
            raise ValueError("provide --input with --operation")
        return operations.compatibility(a.project or Path.cwd(), a.input, a.operation)
    if a.command == "inspect-measured":
        from .measured_audit import inspect

        return inspect(a.record, a.assets, a.sha256)
    if a.command == "compare":
        from .comparison import compare

        return compare(a.root, a.imod, a.relion)
    if a.command == "job":
        return job_cli.dispatch(a)
    if a.command == "import":
        return series.import_bundle(a.root, a.bundle, a.track_source)
    if a.command == "revisions":
        return (
            series.describe(a.root, a.revision)
            if a.revision
            else series.revisions(a.root)
        )
    if a.command == "doctor":
        return diagnostics.doctor(measured=a.measured)
    if a.command == "project":
        match a.action:
            case "create":
                return projects.create(a.home, a.root, a.name or a.root.name)
            case "register":
                return projects.register(a.home, a.root)
            case "list":
                return projects.listing(a.home)
            case "detach":
                return projects.detach(a.home, a.identity)
            case "open":
                return projects.inspect(a.root)
            case "backup":
                return projects.backup(a.root, a.destination, preview=a.preview)
            case "restore":
                return projects.restore(a.root, a.destination, preview=a.preview)
    raise ValueError("unsupported command")


def main() -> int:
    args = parser().parse_args()
    try:
        result = dispatch(args)
        print(terminal.render(args, result))
        if (
            args.command == "intake"
            and args.action == "inspect"
            and isinstance(result, dict)
            and result["status"] != "verified"
        ):
            return 1
        if (
            args.command in ("science", "intake", "sta")
            and args.action
            in ("execute", "resume", "retry", "reconcile", "replay", "run")
            and isinstance(result, dict)
            and result.get("state") in {"failed", "partial", "cancelled"}
        ):
            return 2
        if (
            args.command == "job"
            and args.action in (*job_cli.DIRECT, "run", "retry")
            and isinstance(result, dict)
            and result.get("state") not in ("succeeded", "preview", "new")
        ):
            return 2
        return 0
    except KeyboardInterrupt:
        if args.command != "detector":
            raise
        print(
            json.dumps(
                {
                    "format": "wedge.detector-error/1",
                    "code": "CANCELLED",
                    "error": "detector inspection interrupted",
                }
            ),
            file=sys.stderr,
        )
        return 130
    except (ValueError, OSError, sqlite3.Error, subprocess.SubprocessError) as e:
        if args.command == "science":
            from .requests import Error, Refused

            code = (
                e.code
                if isinstance(e, Refused)
                else (
                    "STORAGE_ERROR"
                    if isinstance(e, (OSError, sqlite3.Error))
                    else "INVALID_REQUEST"
                )
            )
            print(
                Error(
                    format="wedge.science-error/1", code=code, error=str(e)
                ).model_dump_json(),
                file=sys.stderr,
            )
        elif args.command in ("detector", "sta") or (
            args.command == "metadata"
            and args.action
            in (
                "field",
                "fields",
                "evaluate",
                "reconstruction",
                "import",
            )
        ):
            code = (
                "STORAGE_ERROR"
                if isinstance(e, (OSError, sqlite3.Error))
                else "INVALID_INPUT"
            )
            print(
                json.dumps(
                    {
                        "format": f"wedge.{args.command}-error/1",
                        "code": code,
                        "error": str(e),
                    }
                ),
                file=sys.stderr,
            )
        else:
            print(json.dumps({"error": str(e)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
