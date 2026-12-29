"""Offline inventory of native options. Only qualified profiles can run jobs."""

import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, JsonValue, TypeAdapter

from . import native_profiles, profiles
from .geometry import require
from .measured import Record
from .storage import Record as Document

Coverage = Literal["common", "advanced", "experimental", "undocumented", "excluded"]
Kind = Literal[
    "flag",
    "bool",
    "int",
    "float",
    "str",
    "path",
    "int_list",
    "float_list",
    "str_list",
    "tuple",
]
# Native installation names and H0 command names need not match.
PACKAGES = {
    "IMOD": ("imod", profiles.IMOD_RELEASE),
    "WarpTools": ("warp", profiles.WARP_RELEASE),
    "AreTomo3": ("aretomo", profiles.get("aretomo3.global").build),
    "RELION": ("relion", profiles.RELION_RELEASE),
}
TOOLS = {
    **native_profiles.TOOLS,
    "imod.tilt": ("tilt",),
    "imod.tilt-gpu": ("tilt",),
    "imod.bead": ("point2model", "tiltalign"),
    "imod.patch": (
        "tiltxcorr",
        "xftoxg",
        "newstack",
        "imodchopconts",
        "model2point",
        "tiltalign",
        "xfproduct",
    ),
    "warp.motion": ("create_settings", "fs_motion", "WarpWorker2"),
    "warp.ctf": ("create_settings", "fs_ctf", "WarpWorker2"),
    "warp.import": ("create_settings", "ts_import_alignments", "filter_quality"),
    "warp.reconstruct": ("ts_reconstruct", "WarpWorker2"),
    "aretomo3.global": ("AreTomo3",),
    "relion.cpu": ("reconstruct_tomogram",),
    "relion.native-gpu": ("reconstruct_tomogram",),
}


# Partial restrictions stay separate from the option's primary test depth.
# A stable grid with one temporal sample must remain discoverable as common.
PARTIAL = {
    ("WarpTools", "fs_ctf", "grid"): ("experimental", "Z > 1"),
    ("WarpTools", "fs_motion_and_ctf", "c_grid"): ("experimental", "Z > 1"),
    ("IMOD", "ctfplotter", "AutoTruncateAndWeight"): ("experimental", "mode 3"),
    ("AreTomo3", "AreTomo3", "CorrCTF"): ("undocumented", "second argument"),
    ("AreTomo3", "AreTomo3", "McPatch"): ("undocumented", "third argument"),
    ("AreTomo3", "AreTomo3", "DarkTol"): ("undocumented", "zero threshold"),
    ("AreTomo3", "AreTomo3", "kV"): ("undocumented", "zero voltage sentinel"),
}


class Option(Record):
    package: str
    build: str
    tool: str
    option: str
    aliases: list[str]
    roles: list[str]
    evidence: list[str] = Field(min_length=1)
    dependencies: list[str]
    exclusions: list[str]
    overrides: list[str]
    products: list[str]
    resources: list[str]
    engine: str
    summary: str
    units: str
    limits: str
    checks: str
    support: str
    default: JsonValue
    kind: Kind
    coverage: Coverage
    minimum: float | None = None
    maximum: float | None = None
    choices: list[JsonValue] | None = None
    arity: int | None = Field(default=None, ge=1)
    repeatable: bool = False


def package_for(profile: str) -> str | None:
    return next(
        (
            pkg
            for pkg, (stem, _) in PACKAGES.items()
            if profile.startswith(("aretomo3" if stem == "aretomo" else stem) + ".")
        ),
        None,
    )


@lru_cache(maxsize=4)
def _load(
    package: str, path: Path, signature: tuple[int, ...]
) -> tuple[str, list[Option]]:
    raw = path.read_bytes()
    rows = TypeAdapter(list[Option]).validate_json(raw)
    require(
        rows
        and all(o.package == package and o.build == PACKAGES[package][1] for o in rows),
        "catalog package or build mismatch",
    )
    require(
        len({(o.tool, o.option) for o in rows}) == len(rows), "duplicate catalog option"
    )
    return hashlib.sha256(raw).hexdigest(), rows


def _catalog(package: str) -> tuple[str, list[Option]]:
    require(package in PACKAGES, "unknown backend package")
    path = Path(__file__).with_name("catalogs") / (PACKAGES[package][0] + ".json")
    info = path.stat()
    return _load(
        package,
        path,
        (info.st_dev, info.st_ino, info.st_ctime_ns, info.st_mtime_ns, info.st_size),
    )


def identity(profile: str) -> str | None:
    package = package_for(profile)
    return _catalog(package)[0] if package else None


def discover(
    package: str | None = None,
    *,
    tool: str | None = None,
    option: str | None = None,
    coverage: Coverage | None = None,
) -> Document:
    """Return detached option records, without consulting the host or opening projects."""
    require(
        option is None or bool(tool and package),
        "choose a package and tool for option lookup",
    )
    selected = [package] if package is not None else list(PACKAGES)
    rows: list[Option] = []
    hashes = {}
    for name in selected:
        sha, options = _catalog(name)
        hashes[name] = sha
        rows.extend(
            o
            for o in options
            if (tool is None or o.tool == tool)
            and (coverage is None or o.coverage == coverage)
            and (option is None or option == o.option or option in o.aliases)
        )
    require(bool(rows), "no matching native options")
    require(
        option is None or len(rows) == 1, "ambiguous alias, use the full option name"
    )
    keys = {(o.package, o.tool) for o in rows}
    links = [
        {**profiles.get(key).declaration(), "tools": list(tools)}
        for key, tools in TOOLS.items()
        if any((package_for(key), t) in keys for t in tools)
    ]
    restrictions = []
    for o in rows:
        partial = PARTIAL.get((o.package, o.tool, o.option))
        if partial or o.coverage in ("experimental", "undocumented"):
            category, scope = partial or (o.coverage, "entire option")
            restrictions.append(
                dict(
                    package=o.package,
                    tool=o.tool,
                    option=o.option,
                    category=category,
                    scope=scope,
                    limits=o.limits,
                    support=o.support,
                    evidence=o.evidence,
                )
            )
    return {
        "format": "wedge.backend-catalog/1",
        "restrictions": restrictions,
        "sha256": hashes,
        "count": len(rows),
        "coverage": dict(Counter(o.coverage for o in rows)),
        "profiles": links,
        "options": [o.model_dump(mode="json", exclude_unset=True) for o in rows],
    }


def help_text(data: Document) -> str:
    """Summarize a command or show the full definition of a single setting."""
    lines = ["Native inventory · execution requires an eligible science profile"]
    for row in data["options"]:
        names = ", ".join([row["option"], *row["aliases"]])
        default = (
            json.dumps(row["default"], ensure_ascii=False)
            if row["default"] is not None
            else "see limits"
        )
        lines.append(
            f"{row['package']} {row['tool']}  {names}  {row['kind']} ({row['units']})  default {default}  [{row['coverage']}]  {row['summary']}"
        )
        if data["count"] == 1:
            for field in (
                "build",
                "engine",
                "limits",
                "minimum",
                "maximum",
                "choices",
                "arity",
                "repeatable",
                "dependencies",
                "exclusions",
                "overrides",
                "products",
                "resources",
                "support",
                "checks",
                "evidence",
            ):
                value = row.get(field)
                if value is not None and value != []:
                    text = (
                        " · ".join(map(str, value))
                        if isinstance(value, list)
                        else str(value)
                    )
                    lines.append(f"  {field:<14} {text}")
    for p in data["profiles"]:
        lines.append(f"{p['profile']}  {p['qualification']}  {p['scope']}")
    return "\n".join(lines)
