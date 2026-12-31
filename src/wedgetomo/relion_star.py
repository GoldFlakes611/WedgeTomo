"""Pinned RELION tomography tables.

Keep native bytes as evidence. Interpret only the simple, one-table-per-block
form emitted by these managers. A row must fit on one line. Never pad a short
row with the next projection's fields or silently replace a repeated label.
"""

from __future__ import annotations

import math
import re
import shlex
from collections.abc import Mapping, Sequence
from pathlib import Path

from .fields import MAX_BLOCK
from .geometry import require

Tables = dict[str, list[dict[str, str]]]
_NAME = re.compile(r"[a-zA-Z0-9_.+/-]*")
_KEY = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_SPECIAL = ("_", "data_", "loop_", "stop_", "save_", "global_", ";")


def _key(text: str) -> str:
    require(text.startswith("_rln"), f"unknown RELION label {text}")
    value = text[4:]
    require(_KEY.fullmatch(value), f"invalid RELION label {text}")
    return value


def _split(line: str) -> list[str]:
    if "'" not in line and '"' not in line:
        return line.partition("#")[0].split()
    # Quoted values occur in scalar output such as a manager's command.
    return shlex.split(line, comments=True)


def parse(raw: bytes) -> Tables:
    """Return rows by block name, without the data_ and _rln prefixes."""
    require(
        len(raw) <= MAX_BLOCK and b"\x00" not in raw,
        "invalid RELION STAR size or encoding",
    )
    tables: Tables = {}
    rows: list[dict[str, str]] = []
    columns: list[str] = []
    loop = False
    count = 0
    for pos, raw_line in enumerate(raw.decode("utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = _split(line)
        first = parts[0]
        if line.startswith("data_"):
            name = first[5:]
            require(
                len(parts) == 1 and _NAME.fullmatch(name) and name not in tables,
                f"invalid or repeated RELION data block at line {pos}",
            )
            require(not tables or rows or columns, "empty RELION data block")
            rows = []
            tables[name] = rows
            columns = []
            loop = False
            continue
        require(tables, "missing RELION data block")
        if first == "loop_":
            require(
                len(parts) == 1 and not loop and not rows,
                "expected one RELION table per data block",
            )
            loop = True
        elif line.startswith("_"):
            key = _key(first)
            if loop:
                require(
                    len(parts) == 1 and not rows and key not in columns,
                    f"unexpected or repeated RELION loop label {first}",
                )
                ordinal = line.partition("#")[2].strip()
                if ordinal.isdecimal():
                    require(
                        int(ordinal) == len(columns) + 1, "misnumbered RELION columns"
                    )
                columns.append(key)
            else:
                if not rows:
                    rows.append({})
                require(
                    len(parts) == 2 and key not in rows[0],
                    f"missing or repeated RELION scalar {first}",
                )
                rows[0][key] = parts[1]
                count += 1
        else:
            require(
                loop
                and columns
                and len(parts) == len(columns)
                and not first.startswith(_SPECIAL),
                f"malformed RELION table row at line {pos}",
            )
            rows.append(dict(zip(columns, parts, strict=True)))
            count += len(columns)
        require(
            count <= 1_000_000 and len(columns) <= 512,
            "RELION table exceeds profile limits",
        )
    require(tables and (rows or columns), "missing RELION values")
    return tables


def read(path: Path) -> Tables:
    with path.open("rb") as stream:
        return parse(stream.read(MAX_BLOCK + 1))


def _literal(value: str | int | float) -> str:
    require(type(value) in (int, float, str), "expected RELION scalar")
    if isinstance(value, float):
        require(math.isfinite(value), "nonfinite RELION parameter")
    text = str(value)
    require(
        text
        and text.isascii()
        and text.isprintable()
        and not text.startswith(_SPECIAL)
        and not any(c in text for c in " #'\"\\"),
        "expected simple unquoted RELION scalar",
    )
    return text


def encode(block: str, rows: Sequence[Mapping[str, str | int | float]]) -> bytes:
    """Make an ordinary native loop from ordered keyed values."""
    require(
        _NAME.fullmatch(block) and rows and rows[0],
        "invalid RELION block or empty loop",
    )
    columns = list(rows[0])
    lines = [f"data_{block}", "", "loop_"]
    for i, name in enumerate(columns, 1):
        require(_KEY.fullmatch(name), "invalid RELION label")
        lines.append(f"_rln{name} #{i}")
    for row in rows:
        require(row.keys() == rows[0].keys(), "inconsistent RELION row labels")
        lines.append(" ".join(_literal(row[name]) for name in columns))
    result = ("\n".join(lines) + "\n\n").encode("ascii")
    require(len(result) <= MAX_BLOCK, "oversized RELION table")
    return result
