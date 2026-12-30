"""Offline type checks for native option drafts, separate from project eligibility."""

from typing import Any, Literal

from pydantic import Field, JsonValue

from . import backend_catalog
from .backend_catalog import Option
from .geometry import require
from .measured import Name, Record, Sha


class Settings(Record):
    format: Literal["wedge.native-settings/1"]
    package: Name
    build: Name
    tool: Name
    parameters: dict[Name, JsonValue] = Field(min_length=1)


class Draft(Record):
    format: Literal["wedge.native-draft/1"] = "wedge.native-draft/1"
    settings: Settings
    catalog_sha256: Sha
    canonical: dict[str, JsonValue]
    defaults: dict[str, JsonValue]
    derived: dict[str, JsonValue]
    notes: dict[str, list[str]]
    executable: Literal[False] = False


def _one(row: Option, value: Any) -> None:
    name = f"{row.tool}.{row.option}"
    kind = row.kind.removesuffix("_list")
    if row.kind.endswith("_list") or row.kind == "tuple":
        require(isinstance(value, list) and value, f"{name} requires a nonempty array")
        if row.arity is not None:
            require(len(value) == row.arity, f"{name} expects {row.arity} values")
        items = value
    else:
        items = [value]
    for v in items:
        if kind == "int":
            valid = type(v) is int and -(2**31) <= v < 2**31
        elif kind == "float":
            valid = type(v) in (int, float) and abs(v) <= 1.7976931348623157e308
        elif kind in ("flag", "bool"):
            valid = type(v) is bool
        elif kind == "tuple":
            valid = type(v) in (int, float, str)
        else:
            valid = isinstance(v, str)
        require(valid, f"{name} expects {row.kind}")
        if isinstance(v, str):
            require(
                (v.strip() or v == row.default == "")
                and not any(ord(c) < 32 for c in v),
                f"{name} requires nonempty text",
            )
        if type(v) in (int, float):
            require(row.minimum is None or v >= row.minimum, f"{name} below minimum")
            require(row.maximum is None or v <= row.maximum, f"{name} above maximum")
        if row.choices is not None:
            require(v in row.choices, f"{name} value outside allowed choices")


def _interactions(
    package: str, tool: str, values: dict[str, Any]
) -> dict[str, JsonValue]:
    """Resolve interactions independent of the selected files or native runtime."""
    derived: dict[str, JsonValue] = {}
    if package == "WarpTools":
        from . import warp_options

        return warp_options.check(tool, values)
    if package == "RELION" and tool == "reconstruct_tomogram":
        for field in ("SNR", "bin"):
            if field in values:
                require(values[field] > 0, f"{field} must be positive")
        if values.get("binned_angpix", -1) > 0:
            derived["spacing_source"] = "binned_angpix"
        if values.get("fourier"):
            derived["ctf"] = True
        else:
            # reconstruct_tomogram.cpp 116–122, 153–156 and 783–813
            ctf = bool(values.get("ctf") or values.get("skip_wiener"))
            weight = not (values.get("no_weight") or values.get("pre_weight"))
            derived.update(
                ctf=ctf,
                applyWeight=weight,
                wiener_division=(weight or ctf)
                and not values.get("skip_wiener", False),
            )
    if package == "AreTomo3":
        from . import aretomo_options

        return aretomo_options.check(tool, values)
    if package == "IMOD" and tool == "tilt":
        if "SLICE" in values:
            rows = values["SLICE"]
            require(
                len(rows) == 2 or len(rows) == 3 and rows[2] == 1,
                "IMOD 5.1.12 SLICE requires a start, end and optional unit step",
            )
        if "DENSWEIGHT" in values:
            count, *weights = values["DENSWEIGHT"]
            require(
                count >= 0
                and count == int(count)
                and (not weights or len(weights) == count),
                "DENSWEIGHT requires a count and either no weights or one per interval",
            )
        if "UseGPU" in values:
            require(
                values.get("ActionIfGPUFails") == [2, 2],
                "GPU requests require both failure actions set to 2",
            )
        if "COSINTERP" in values:
            order, *factor = values["COSINTERP"]
            require(
                order in range(4) and len(factor) <= 1 and all(v > 0 for v in factor),
                "invalid COSINTERP order or sampling",
            )
    return derived


def validate(settings: Settings) -> Draft:
    """Check a partial collection of options. Never infer readiness or run user text."""
    settings = Settings.model_validate(settings)
    sha, rows = backend_catalog._catalog(settings.package)
    require(
        settings.build == backend_catalog.PACKAGES[settings.package][1],
        "native build does not match catalog",
    )
    options = {o.option: o for o in rows if o.tool == settings.tool}
    require(options, "unknown native tool")
    values: dict[str, JsonValue] = {}
    notes = {}
    for key, value in settings.parameters.items():
        # Keep H0 duplicate spellings visible in discovery. Resolve only the
        # documented alternates here, before checking for conflicting values.
        if settings.package == "AreTomo3":
            key = {"Kv": "kV", "gain": "Gain"}.get(key, key)
        matches = [o for o in options.values() if key == o.option or key in o.aliases]
        require(len(matches) == 1, f"unknown or ambiguous option {key}")
        row = matches[0]
        require(row.option not in values, f"duplicate native setting {row.option}")
        require(
            row.coverage in ("common", "advanced"), f"{row.option} is {row.coverage}"
        )
        if row.repeatable:
            require(
                type(value) is list and value, f"{key} expects a list of occurrences"
            )
            assert isinstance(value, list)
            for entry in value:
                _one(row, entry)
        else:
            _one(row, value)
        values[row.option] = value
        notes[row.option] = [
            row.limits,
            *row.dependencies,
            *row.exclusions,
            *row.overrides,
            row.support,
        ]
    for name in values:
        for other in options[name].exclusions:
            if (
                other in values
                and values[name] is not False
                and values[other] is not False
            ):
                raise ValueError(f"{name} excludes {other}")
    derived = _interactions(settings.package, settings.tool, values)
    defaults = {
        k: o.default
        for k, o in options.items()
        if k not in values and o.coverage in ("common", "advanced")
    }
    return Draft(
        settings=settings,
        catalog_sha256=sha,
        canonical=values,
        defaults=defaults,
        derived=derived,
        notes=notes,
    )
