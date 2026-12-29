"""Index pinned help, manuals, source switches and executed Stage 4 settings.

Run offline on the qualification workstation. Never invoke a native tool, follow
a path from an imported job or use these observations to enable a capability.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from wedgetomo import snapshot
from wedgetomo.science import Command
from wedgetomo.storage import digest

IMOD = {
    "alignframes": "motion dose",
    "point2model": "tracks",
    "tiltalign": "alignment refinement",
    "tiltxcorr": "alignment",
    "imodchopconts": "tracks",
    "model2point": "tracks",
    "xfproduct": "geometry",
    "xftoxg": "geometry",
    "newstack": "assembly geometry",
    "tilt": "reconstruction",
    "ctfplotter": "estimation",
    "ctfphaseflip": "correction",
    "mtffilter": "dose",
    "beadtrack": "tracks",
    "alignlog": "quality",
}
WARP = {
    "create_settings": "acquisition",
    "change_selection": "selection",
    "move_data": "transfer",
    "filter_quality": "quality",
    "fs_motion": "motion dose",
    "fs_motion_and_ctf": "motion dose estimation",
    "fs_export_micrographs": "motion dose",
    "fs_ctf": "estimation",
    "ts_import": "acquisition",
    "ts_stack": "assembly",
    "ts_aretomo3": "assembly alignment",
    "ts_aretomo": "assembly alignment",
    "ts_etomo_fiducials": "assembly alignment tracks",
    "ts_etomo_patches": "assembly alignment",
    "ts_import_alignments": "geometry",
    "ts_eval_model": "geometry",
    "ts_autolevel": "refinement",
    "ts_ctf": "estimation refinement",
    "ts_defocus_hand": "quality",
    "ts_reconstruct": "reconstruction correction dose",
}
RELION = {
    "motioncorr_runner.cpp": "motion dose",
    "ctffind_runner.cpp": "estimation",
    "align_tiltseries_runner.cpp": "assembly alignment",
    "jaz/tomography/programs/reconstruct_tomogram.cpp": "reconstruction dose correction",
    "jaz/tomography/programs/ctf_refinement.cpp": "refinement",
    "jaz/tomography/programs/tomo_ctf.cpp": "estimation",
}
BUILDS = {
    "IMOD": "5.1.12",
    "WarpTools": "2.0.0dev41",
    "AreTomo3": "2.2.2",
    "RELION": "5.1.1 e7823d2",
}


@dataclass
class Option:
    package: str
    tool: str
    option: str
    roles: list[str]
    evidence: list[dict[str, str | int]] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)


def index(help_dir: Path, autodoc: Path, relion: Path) -> dict[str, Any]:
    """Retain line references instead of redistributing the native manuals."""
    sources = {}
    records: dict[tuple[str, str, str], Option] = {}

    def scan(
        package: str, tool: str, roles: str, path: Path, pattern: str, kind: str
    ) -> None:
        raw = path.read_bytes()
        key = f"{package}/{path.name}"
        sources[key] = hashlib.sha256(raw).hexdigest()
        for number, line in enumerate(raw.decode(errors="replace").splitlines(), 1):
            if kind == "source" and line.lstrip().startswith("//"):
                continue
            for name in re.findall(pattern, line):
                item = records.setdefault(
                    (package, tool, name),
                    Option(package, tool, name, roles.split()),
                )
                item.evidence.append(dict(source=key, line=number, kind=kind))
                if (
                    package == "WarpTools"
                    and line.startswith("-")
                    and not line.startswith("--")
                ):
                    item.aliases = [line[1]]
                if package == "IMOD" and kind == "help":
                    item.aliases = [
                        a
                        for a in re.findall(r"-(\w+)", line.split("  OR  ")[0])
                        if a != name
                    ]

    for tool, roles in IMOD.items():
        scan(
            "IMOD",
            tool,
            roles,
            autodoc / f"{tool}.adoc",
            r"^\[Field\s*=\s*([^\] ]+)",
            "autodoc",
        )
        path = help_dir / f"{tool}.txt"
        if path.exists():
            scan("IMOD", tool, roles, path, r"^ -(?:.*? OR +-)?([a-zA-Z]\w*)", "help")
    for tool, roles in WARP.items():
        scan(
            "WarpTools",
            tool,
            roles,
            help_dir / f"{tool}.txt",
            r"^(?:-\w, +)?--([a-zA-Z][\w-]*)",
            "help",
        )
    roles = "motion assembly estimation alignment geometry correction dose reconstruction quality"
    scan(
        "AreTomo3",
        "AreTomo3",
        roles,
        help_dir / "AreTomo3.txt",
        r"^-([A-Za-z]\w*)",
        "help",
    )
    scan(
        "AreTomo3",
        "AreTomo3",
        roles,
        help_dir / "at-manual.txt",
        r"(?<!\S)-((?!Xptxas\b|O2\b)[A-Z][A-Za-z0-9]+|kV)\b",
        "manual-2.2.0",
    )
    for file, roles in RELION.items():
        scan(
            "RELION",
            Path(file).stem,
            roles,
            relion / file,
            r'(?:getOption|checkOption)\(\s*"--([\w-]+)"',
            "source",
        )
    scan(
        "RELION",
        "reconstruct_tomogram",
        RELION["jaz/tomography/programs/reconstruct_tomogram.cpp"],
        help_dir / "relion.txt",
        r"^\s+--([\w-]+)",
        "help",
    )
    return dict(
        format="wedge.option-index/1",
        builds=BUILDS,
        sources=sources,
        options=[asdict(records[k]) for k in sorted(records)],
    )


def switches(
    command: Command, lookup: dict[tuple[str, str], str]
) -> Iterator[dict[str, str | None]]:
    """Match complete spellings and advertised aliases only. Keep unknowns visible."""
    tool = command.program
    args = command.arguments
    if tool == "WarpTools" and args:
        tool, *rest = args
        args = tuple(rest)
    elif tool == "relion_tomo_reconstruct_tomogram":
        tool = "reconstruct_tomogram"
    elif tool == "tilt-gpu":
        tool = "tilt"
    for token in args:
        match = re.fullmatch(r"--?([A-Za-z][\w-]*)(?:=.*)?", token)
        if match:
            name = match[1]
            yield dict(tool=tool, spelling=name, option=lookup.get((tool, name)))


def commands(root: Path, options: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    lookup = {
        (o["tool"], alias): o["option"]
        for o in options
        for alias in [o["option"], *o["aliases"]]
    }

    for path in sorted(root.rglob("job.wtmd")):
        job = snapshot.read(path).header.provenance
        execution = job.execution
        if execution.commands:
            yield dict(
                revision=job.source.revision,
                sha256=digest(path),
                switches=[
                    s for cmd in execution.commands for s in switches(cmd, lookup)
                ],
                execution=execution.model_dump(mode="json"),
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("help-dir", "autodoc", "relion", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--project", type=Path)
    args = parser.parse_args()
    result = index(args.help_dir, args.autodoc, args.relion)
    if args.project:
        result["executions"] = list(commands(args.project, result["options"]))
    with args.output.open("x") as dest:
        json.dump(result, dest, indent=2, sort_keys=True, allow_nan=False)
        dest.write("\n")
    print(Counter(o["package"] for o in result["options"]))
    print(len(result.get("executions", [])), "executions")


if __name__ == "__main__":
    main()
