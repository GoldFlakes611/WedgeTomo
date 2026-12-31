"""Replay a single-series STA pilot through installed WedgeTomo services."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import m_refinement
import tutorial_choices as choices
from recipe_steps import options, play

from wedgetomo import sta_files, storage
from wedgetomo.geometry import require
from wedgetomo.measured import Name, Record, Size
from wedgetomo.recipes import AnalysisRequest, Recipe, Resources


class Step(Record):
    operation: Name
    pins: dict[Name, Name]
    timeout_s: Size
    settings: storage.Record


class Route(Record):
    series: Name
    steps: dict[Name, Step]

    @property
    def order(self) -> tuple[str, ...]:
        extra = m_refinement.TUTORIAL if self.series == "TS_1" else ()
        return (*self.steps, *extra)


def load(route: str) -> Route:
    path = Path(__file__).with_name(route + ".json")
    return Route.model_validate_json(path.read_bytes())


def product(root: Path, revision: str, basename: str) -> str:
    files = sta_files.tree(root, revision).files
    names = [n for n in files if Path(n).name == basename]
    require(len(names) == 1, f"expected one {basename} on revision {revision}")
    return names[0]


def recipe(
    root: Path,
    route: Route,
    label: str,
    ids: dict[str, str],
    raw: Path,
    asset: Path | None,
) -> Recipe:
    if label not in route.steps:
        return m_refinement.recipe(root, label, ids)
    step = route.steps[label]
    pins = {role: ids[prior] for role, prior in step.pins.items()}
    s = deepcopy(step.settings)
    if step.operation in ("relion-import", "warp-settings"):
        acquisition = s.get("acquisition", s)
        for f in [acquisition["mdoc"], *acquisition["movies"], acquisition["gain"]]:
            if f:
                f["path"] = str(raw / f["path"])
    if label in ("handoff", "template"):
        dest = s["protein"] if label == "handoff" else s
        if asset is None:
            raise ValueError(
                f"supply --asset with the local copy from {dest.get('source') or s['registration']['source']}"
            )
        dest["path"] = str(asset)
    if s.get("checkpoint"):
        s["checkpoint"] = product(root, pins["checkpoint"], s["checkpoint"])
    if s.get("name"):
        s["name"] = product(root, pins["map"], s["name"])
    for role, basename in (s.get("names") or {}).items():
        s["names"][role] = product(root, pins.get(role) or pins["data"], basename)
    if label == "spheres":
        s["sha256"] = sta_files.tree(root, pins["series"]).need(s["display"]).sha256
    if label == "subset":
        s["ids"] = choices.sample(
            root, ids["recon"], pins["particles"], route.steps["extract"].settings
        )
    if label == "model-selection":
        s["ids"] = choices.balanced(root, pins["particles"])
    if label == "halves":
        s["halves"] = choices.split(root, pins["particles"])
    if s.get("distance_A"):
        s["precedence"] = choices.sources(root, pins["particles"])
    request = AnalysisRequest(operation=step.operation, series=route.series, settings=s)
    return Recipe(
        kind="sta",
        pins=pins,
        parameters=request.model_dump(mode="json"),
        resources=Resources(timeout_s=step.timeout_s),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=["relion", "warp"])
    parser.add_argument(
        "project", type=Path, help="new directory or the same project on resume"
    )
    parser.add_argument(
        "--raw",
        type=Path,
        required=True,
        help="parent of the EMPIAR 10164 or 10491 directory",
    )
    parser.add_argument(
        "--asset",
        type=Path,
        help="5L93 FASTA for RELION or uncompressed EMD-15854 map for Warp",
    )
    options(parser, "")
    args = parser.parse_args()
    args.group = args.group or args.route.capitalize() + "STA"
    route = load(args.route)
    raw = args.raw.resolve()
    asset = args.asset.resolve() if args.asset else None

    def build(root: Path, label: str, ids: dict[str, str]) -> Recipe:
        return recipe(root, route, label, ids, raw, asset)

    if not args.project.exists():
        storage.initialize(args.project, f"Tutorial {route.series}")
    play(args.project, route.order, build, {}, args, review=choices.review)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
