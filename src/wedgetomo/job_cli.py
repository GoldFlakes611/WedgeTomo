"""Translate CLI arguments to typed job requests. No backend execution logic."""

import argparse
from pathlib import Path
from typing import Any

from . import authority, jobs, master, operations, retention, runner
from .geometry import require
from .recipes import Resources
from .storage import MARKER

DIRECT = {
    "import": "inspect and import MDOC/TIFF, measured v1 or MRC2014",
    "align": "estimate a global alignment with IMOD",
    "reconstruct": "reconstruct aligned projections with IMOD or RELION",
    "exclude": "record an alternate selection by image ID",
    "collect": "create or update an ordered series collection",
    "extract-volume": "select an attached tomogram without refitting",
    "link": "check grid compatibility and link volume, reference and mask",
    "submit": "check, save or run an exported JSON definition",
}
MANAGEMENT = {
    "list": "list active jobs and latest results",
    "info": "inspect effective settings, inputs and immutable attempts",
    "config": "export a reusable JSON definition to stdout",
    "clone": "create an independent job from a definition",
    "status": "show state and attempts or list visible jobs",
    "logs": "print captured logs (latest attempt by default)",
    "run": "run a fresh attempt synchronously",
    "retry": "make a distinct attempt after failure or cancellation",
    "cancel": "request cancellation from a second terminal",
    "reconcile": "resolve an abandoned run without resubmission",
    "remove": "hide from active jobs without deleting history",
    "clear": "preview or clear one revision's primary output",
    "reset": "preview a fresh generation of an editable job, retaining historical revisions",
}


class Once(argparse.Action):
    """Reject repeated scalar options instead of silently keeping the last value."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        if getattr(namespace, self.dest, None) is not None:
            raise argparse.ArgumentError(self, "supply this option once")
        setattr(namespace, self.dest, values)


def project_options(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--project",
        type=Path,
        action=Once,
        help="project root (default current directory)",
    )
    p.add_argument(
        "--json", action="store_true", help="write machine-readable JSON to stdout"
    )


def _direct(p: argparse.ArgumentParser, name: str) -> None:
    project_options(p)
    p.add_argument(
        "--output",
        action=Once,
        metavar="OPERATION/NAME",
        help="new project-relative folder (default Operation/jobNNN)",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        "--check",
        action="store_true",
        help="inspect inputs and defaults without reserving a job, launching a backend or publishing",
    )
    mode.add_argument(
        "--save-only",
        action="store_true",
        help="save a validated definition without running it",
    )
    if name == "submit":
        p.add_argument(
            "--config",
            type=Path,
            action=Once,
            required=True,
            help="JSON from wedge job config JOB",
        )
        return
    group = p.add_argument_group("Scientific inputs and parameters")
    group.add_argument(
        "--input",
        action="append",
        required=True,
        help=(
            "MDOC, measured JSON, directory for a single series, or MRC map"
            if name == "import"
            else "job number, project job folder, JOB@ATTEMPT or revision ID"
            + (" (repeat in member order)" if name == "collect" else "")
        ),
    )
    if name in ("import", "collect"):
        group.add_argument(
            "--previous",
            action=Once,
            help="previous result to supersede without changing it",
        )
    if name in ("import", "exclude"):
        group.add_argument(
            "--reason",
            required=name == "exclude",
            action=Once,
            help="explanation for the change (required with --previous)"
            if name == "import"
            else "reason saved with every exclusion",
        )
    if name in ("import", "link"):
        group.add_argument(
            "--reference",
            action=Once,
            required=name == "link",
            help="reference revision or job (required for a mask)",
        )
    if name == "import":
        group.add_argument(
            "--type",
            choices=(
                "acquisition",
                "tilt-series",
                "alignment",
                "reference",
                "mask",
                "tomogram",
            ),
            action=Once,
            help="required for MRC maps, inferred for MDOC or measured v1",
        )
        group.add_argument(
            "--movies",
            action=Once,
            help="TIFF directory for raw MDOC (default frames/)",
        )
        group.add_argument(
            "--gain",
            action=Once,
            help="raw acquisition gain MRC (default detect gain_ref.mrc)",
        )
        group.add_argument(
            "--acquisition",
            action=Once,
            help="check measured JSON against a pinned raw acquisition",
        )
        group.add_argument(
            "--assets", action=Once, help="asset root (default record's parent)"
        )
        group.add_argument(
            "--sha256",
            action=Once,
            help="expected SHA-256 (default hash the original now)",
        )
        group.add_argument(
            "--track-source",
            action="store_true",
            default=None,
            help="also audit original paths on reopen",
        )
        group.add_argument(
            "--angpix",
            action=Once,
            type=float,
            help="isotropic Å/px for an MRC or MDOC with missing sampling",
        )
    elif name == "exclude":
        group.add_argument(
            "--exclude",
            dest="ids",
            required=True,
            action="append",
            help="included image ID (repeat for multiple exclusions)",
        )
    elif name == "collect":
        group.add_argument(
            "--name",
            required=True,
            action=Once,
            help="collection name, unchanged when revising",
        )
    elif name == "extract-volume":
        group.add_argument(
            "--index",
            action=Once,
            required=True,
            type=int,
            help="zero-based volume index from the external alignment",
        )
    elif name == "link":
        group.add_argument(
            "--mask",
            required=True,
            action=Once,
            help="mask revision linked to the exact reference",
        )
    if name in ("align", "reconstruct"):
        align = name == "align"
        group.add_argument(
            "--backend",
            choices=("imod",) if align else ("imod", "relion"),
            required=True,
            action=Once,
            help="qualified CPU implementation",
        )
        if align:
            imod = p.add_argument_group(
                "IMOD 5.1.12 · measured TS_1 or P1 synthetic calibration"
            )
            imod.add_argument(
                "--method",
                action=Once,
                choices=("global-fiducials", "patch-tracking"),
                help="fixed tilts, defaults to patch-tracking for TS_1 or global-fiducials for P1",
            )
            for flag, size in (
                ("--patch-size-px", 100),
                ("--patches-x", 6),
                ("--patches-y", 4),
            ):
                imod.add_argument(
                    flag,
                    type=int,
                    action=Once,
                    help=f"TS_1 patch tracking only (default and qualified value {size})",
                )
            imod.add_argument(
                "--binning",
                "--bin",
                type=int,
                action=Once,
                help="additional integer sampling factor (default and only value 1)",
            )
        else:
            engines = p.add_argument_group(
                "IMOD 5.1.12 weighted back projection · RELION 5.1.1 double unweighted reconstruction"
            )
            engines.add_argument(
                "--method",
                choices=("weighted-back-projection", "unweighted-back-projection"),
                action=Once,
                help="TS_1 only. IMOD requires weighted, RELION unweighted (default by backend)",
            )
            engines.add_argument(
                "--thickness-px",
                type=int,
                action=Once,
                help="output depth in pixels (TS_1 requires 78, P1 requires 64, inferred by profile)",
            )
            engines.add_argument(
                "--ctf",
                action="store_true",
                default=None,
                help="request CTF correction (default off, unsupported)",
            )
            engines.add_argument(
                "--dose-weight",
                action="store_true",
                default=None,
                help="request dose weighting (default off, unsupported)",
            )
        p.epilog = "Inherit ordered projections, sampling, axis, exclusions and prior corrections. Output geometry is calculated from the qualified profile. No implicit resampling. Use --dry-run to inspect."
    else:
        group.add_argument(
            "--backend",
            choices=("wedge",),
            action=Once,
            help="built-in operation (default wedge)",
        )
    resources = p.add_argument_group("CPU resources")
    resources.add_argument(
        "--threads",
        action=Once,
        type=int,
        help="worker thread count (default and only value 1)",
    )
    resources.add_argument(
        "--timeout-s",
        action=Once,
        type=int,
        help="execution timeout in seconds (1–3600, default 120)",
    )


def add(parent: argparse.ArgumentParser) -> None:
    actions = parent.add_subparsers(dest="action", required=True)
    for name, what in DIRECT.items():
        _direct(
            actions.add_parser(
                name, help=what, description=what[:1].upper() + what[1:]
            ),
            name,
        )
    for name, what in MANAGEMENT.items():
        p = actions.add_parser(name, help=what, description=what[:1].upper() + what[1:])
        project_options(p)
        if name != "list":
            p.add_argument(
                "first",
                metavar="JOB",
                nargs="?" if name == "status" else None,
                help="job number or folder (clear also accepts a revision ID or JOB@ATTEMPT)",
            )
            p.add_argument("second", nargs="?", help=argparse.SUPPRESS)
        if name == "clone":
            p.add_argument("--output", action=Once, metavar="OPERATION/NAME")
        elif name == "logs":
            p.add_argument("--attempt", type=int, action=Once)
        elif name == "reset":
            p.add_argument(
                "--apply",
                action="store_true",
                help="return this terminal job to building",
            )
        elif name == "clear":
            p.add_argument(
                "--apply",
                action="store_true",
                help="apply after reviewing the default impact preview",
            )
            p.add_argument(
                "--archive",
                type=Path,
                action=Once,
                help="exclusive new external file for a verified copy",
            )
    actions.add_parser("template", help="print a P1 JSON job template").add_argument(
        "kind", choices=sorted(jobs.PARAMETERS)
    )
    actions.add_parser(
        "validate", help="check JSON and resolve parameters"
    ).add_argument("file", type=Path)
    for name, what in {
        "create": "save a persistent JSON definition",
        "edit": "replace a legacy job's future configuration",
        "connect": "pin a legacy job to a specific immutable revision",
    }.items():
        p = actions.add_parser(name, help=what)
        p.add_argument("root", type=Path)
        if name != "create":
            p.add_argument("job", type=int)
        if name == "connect":
            p.add_argument("revision")
        else:
            p.add_argument("file", type=Path)


def _submit(a: argparse.Namespace) -> object:
    root = a.project or Path.cwd()
    if a.action == "submit":
        c = jobs.read(a.config)
    else:
        data = vars(a)
        roles = {
            key: data[key]
            for key in ("reference", "mask", "previous", "acquisition")
            if data.get(key) is not None
        }
        pars = {
            key: data[key]
            for key in (
                "type",
                "assets",
                "movies",
                "gain",
                "sha256",
                "angpix",
                "track_source",
                "ids",
                "reason",
                "name",
                "index",
                "method",
                "binning",
                "patch_size_px",
                "patches_x",
                "patches_y",
                "thickness_px",
                "ctf",
                "dose_weight",
            )
            if data.get(key) is not None
        }
        cpu = Resources.model_validate(
            {
                key: data[key]
                for key in ("threads", "timeout_s")
                if data.get(key) is not None
            }
        )
        c = operations.definition(root, a.action, a.input, roles, pars, cpu, a.backend)
    return operations.submit(
        root, c, output=a.output, dry_run=a.dry_run, save_only=a.save_only
    )


def dispatch(a: argparse.Namespace) -> object:
    if a.action in DIRECT:
        return _submit(a)
    match a.action:
        case "template":
            return jobs.template(a.kind)
        case "validate":
            c = jobs.read(a.file)
            return {"config": c.model_dump(), "effective": c.effective()}
        case "create":
            return jobs.create(a.root, jobs.read(a.file))
        case "edit" | "connect":
            value = jobs.read(a.file) if a.action == "edit" else a.revision
            try:
                return jobs.change(a.root, a.job, value)
            except authority.ManagedProject:
                if not isinstance(value, jobs.Config | str):
                    raise ValueError("scientific workflows are immutable") from None
                return master.request(
                    a.home,
                    master.Command(
                        action="edit",
                        project=str(a.root.resolve()),
                        numbers=[a.job],
                        config=value,
                    ),
                )
        case "list":
            return operations.listing(a.project or Path.cwd())
    root, token = a.project or Path.cwd(), a.first
    if a.second is not None:
        require(
            a.project is None, "choose either --project or the legacy ROOT JOB syntax"
        )
        root, token = Path(a.first), a.second
        a.json = True
    elif (
        a.action == "status"
        and token
        and not a.project
        and (Path(token) / MARKER).is_file()
    ):
        root, token, a.json = Path(token), None, True
    if a.action == "clear":
        return retention.clear(
            root, operations.pin(root, token), apply=a.apply, archive=a.archive
        )
    if token is None:
        return jobs.status(root)
    job = operations.job_number(root, token)
    match a.action:
        case "status":
            return jobs.status(root, job)
        case "reset":
            from .reset import reset

            try:
                return reset(root, job, apply=a.apply)
            except authority.ManagedProject:
                return master.request(
                    a.home,
                    master.Command(
                        action="reset", project=str(root.resolve()), numbers=[job]
                    ),
                )
        case "config":
            return operations.configuration(root, job)
        case "info":
            return operations.info(root, job)
        case "logs":
            return jobs.logs(root, job, a.attempt)
        case "run" | "retry":
            try:
                return runner.run(root, job, retry=a.action == "retry")
            except authority.ManagedProject:
                return master.foreground(a.home, root, job, a.action == "retry")
        case "cancel":
            try:
                return jobs.cancel(root, job)
            except authority.ManagedProject:
                return master.request(
                    a.home,
                    master.Command(
                        action="cancel", project=str(root.resolve()), numbers=[job]
                    ),
                )
        case "reconcile":
            return runner.reconcile(root, job)
        case "clone":
            return jobs.clone(root, job, output=a.output)
        case "remove":
            return jobs.remove(root, job)
    raise ValueError("unknown job operation")
