"""Render typed IMOD 5.1.12 PIP entries without running a processing job."""

from typing import Literal

from pydantic import JsonValue

from . import backend_catalog, backend_settings
from .backend_settings import Settings
from .geometry import require
from .measured import Record, Sha


class Invocation(Record):
    """Native argument boundaries and input text for a partial configuration."""

    format: Literal["wedge.imod-invocation/1"] = "wedge.imod-invocation/1"
    program: str
    build: str
    catalog_sha256: Sha
    canonical: dict[str, JsonValue]
    argv: list[str]
    stdin: str
    transport: dict[str, str]
    notes: dict[str, list[str]]
    executable: Literal[False] = False


# The Autodoc declares a boolean but the program calls PipGetFloat or
# PipGetTwoFloats. A bare switch would consume only the name and store 1.
_NUMERIC_LINES = {
    ("ctfplotter", "TestInversionAndExit"),
    ("tiltalign", "CVCoverageTargetOrFactor"),
    ("tiltalign", "CVMinAndMaxCoverageFactor"),
}
_PARAMETER_FILES = {"ParameterFile", "Parameter"}
_FORTRAN = {"model2point", "mtffilter", "newstack", "tiltxcorr", "xfproduct", "xftoxg"}


def _token(value: JsonValue, kind: str) -> str:
    if isinstance(value, list):
        return ",".join(_token(v, kind.removesuffix("_list")) for v in value)
    if isinstance(value, bool):
        return "1" if value else "0"
    if kind == "float":
        # PIP reads through strtod and converts to a native float. Avoid
        # introducing another rounding step in the string representation.
        assert isinstance(value, (int, float))
        require(
            value == 0 or 2.0**-150 < abs(value) <= float.fromhex("0x1.fffffep127"),
            "value outside the native IMOD float range",
        )
    return str(value)


def compile(settings: Settings) -> Invocation:
    """Resolve aliases and map only explicit settings, preserving repeated entries.

    A parameter file is a native input, read by PIP before the supplied
    overrides. Its contents and the job's input-dependent constraints still
    need checking at execution time in the qualified workflow.
    """
    require(settings.package == "IMOD", "expected IMOD settings")
    draft = backend_settings.validate(settings)
    tool = draft.settings.tool
    sha, rows = backend_catalog._catalog("IMOD")
    require(sha == draft.catalog_sha256, "IMOD catalog changed during compilation")
    options = {row.option: row for row in rows if row.tool == tool}
    values = draft.canonical
    if tool == "ctfplotter":
        require(
            values.get("SaveAndExit") is not False,
            "headless ctfplotter forces SaveAndExit",
        )
    if tool == "model2point":
        require(
            not {"FloatingPoint", "IntegerOutput"} <= values.keys(),
            "model2point cannot read both FloatingPoint and IntegerOutput",
        )

    args: list[str] = []
    lines: list[str] = []
    transport: dict[str, str] = {}
    stdin = values.get("StandardInput")
    if "StandardInput" in values:
        transport["StandardInput"] = "argv" if stdin else "omitted"

    # PF entries are argv-only. Scalar overrides follow, and repeated
    # occurrences append in their supplied order (PIP AddValueString).
    for key in sorted(values, key=lambda k: (k not in _PARAMETER_FILES, k)):
        if key in {"StandardInput", "usage"}:
            continue
        value = values[key]
        if tool == "alignlog":
            # alignlog dispatches literal sys.argv selectors itself.
            transport[key] = "argv" if value else "omitted"
            if value:
                args.append("-" + key)
            continue
        line = (stdin is True and key not in _PARAMETER_FILES) or (
            value is False or (tool, key) in _NUMERIC_LINES
        )
        require(not line or stdin is not False, f"{key} requires StandardInput")
        transport[key] = "stdin" if line else "argv"
        option = options[key]
        entries = value if option.repeatable else [value]
        assert isinstance(entries, list)
        for entry in entries:
            text = _token(entry, option.kind)
            if line:
                # ReadParamFile treats '#' as a comment and a leading '='
                # as a separator. PipReadNextLine strips outer whitespace.
                require(
                    text == text.strip()
                    and "#" not in text
                    and not text.startswith("="),
                    f"{key} cannot be represented faithfully in PIP line input",
                )
                rendered = f"{key} {text}"
                require(
                    len(rendered.encode()) <= 102397,
                    f"{key} exceeds the PIP line buffer",
                )
                lines.append(rendered)
            else:
                args.append("-" + key)
                if entry is not True:
                    if tool in _FORTRAN:
                        require(
                            text == text.rstrip(" ") and len(text.encode()) < 1024,
                            f"{key} cannot be represented in a Fortran PIP argument",
                        )
                    args.append(text)

    if lines or stdin is True:
        args.append("-StandardInput")
        lines.append("EndInput")
    if "usage" in values:
        # Fortran tests for presence of help even on a false line.
        transport["usage"] = "argv" if values["usage"] else "omitted"
        if values["usage"]:
            args.append("-help")
    return Invocation(
        program=tool,
        build=draft.settings.build,
        catalog_sha256=sha,
        canonical=values,
        argv=args,
        stdin="".join(line + "\n" for line in lines),
        transport=transport,
        notes=draft.notes,
    )
