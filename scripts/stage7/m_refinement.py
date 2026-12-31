"""Replay the TS_1 M tutorial and its two RELION return branches."""

from __future__ import annotations

import argparse
from pathlib import Path

from recipe_steps import options, play

from wedgetomo import (
    selections,
    sta_assets,
    sta_devices,
    sta_jobs,
    sta_m_state,
    sta_particles,
    sta_refine,
    sta_relion,
    sta_warp_export,
)
from wedgetomo import sta_m_native as m
from wedgetomo.geometry import require
from wedgetomo.measured import Record
from wedgetomo.recipes import Recipe

SETUP = ("population", "source", "species", "check")
TUTORIAL = (
    *SETUP,
    "first",
    "second",
    "angles",
    "optics",
    "items",
    "reweight",
    "frames",
    "poses",
    "samples",
    "final",
)
UNCHANGED = ("same", "fixed")
RETURN = (
    "rigid",
    "updated",
    "rigid-pick",
    "fresh",
    "m-reference",
    "regenerated",
    "back-fit",
    "back-join",
    "back-mask",
    "back-pick",
    "back-source",
    "back-species",
    "back-check",
)
ROUTES = {
    "tutorial": TUTORIAL,
    "unchanged": (*SETUP, *UNCHANGED),
    "return": (*SETUP, *RETURN),
    "all": (*TUTORIAL, *UNCHANGED, *RETURN),
}

GPU = sta_devices.Request(layout=((0,),), vram_mib=5632)
RANKS = sta_devices.Request(layout=((0,), (0,)), vram_mib=5300)


def half_selection(root: Path, revision: str, count: int) -> selections.Edit:
    data = sta_particles.load(root, revision)
    halves = [
        sorted(uid for uid, p in data.rows.items() if p.half == k) for k in (1, 2)
    ]
    require(all(len(h) >= count for h in halves), "insufficient particles in a half")
    ids = tuple(h[i] for i in range(count) for h in halves)
    reason = (
        "Selected first 32 per M half by stable ID, interleaved, keeping both half sets in the Warp return"
        if count == 32
        else "Return first 16 lexical stable IDs per half in alternating order, preserve parent 64-particle half reference"
    )
    return selections.Edit(ids=ids, reason=reason)


def relion_map(root: Path, revision: str) -> str:
    fit = sta_relion.load(root, revision)
    (name,) = (
        n
        for n, asset in fit.maps.items()
        if asset.registration.role == "reference" and n.endswith("run_class001.mrc")
    )
    return name


def m_maps(root: Path, revision: str) -> dict[str, str]:
    species = sta_m_state.load(root, revision).species
    if not species:
        raise ValueError("choose a populated M revision")
    return dict(
        reference=species.prefix + "_filt.mrc", mask=species.prefix + "_mask.mrc"
    )


def recipe(root: Path, label: str, ids: dict[str, str]) -> Recipe:
    """Build a typed request from exact revisions, never a guessed native path."""

    def job(
        operation: str, settings: Record, seconds: int = 120, **links: str
    ) -> Recipe:
        return sta_jobs.request(
            operation,
            "TS_1",
            {role: ids[step] for role, step in links.items()},
            settings,
            timeout_s=seconds,
        )

    if label == "population":
        return job("m-population", m.Named(name="pilot"))
    if label in ("source", "back-source"):
        back = label == "back-source"
        return job(
            "m-source",
            m.Named(name="returned" if back else "tomography"),
            400 if back else 240,
            population="population",
            series="updated" if back else "recon",
        )
    if label in ("species", "back-species"):
        if label == "species":
            return job(
                "m-species",
                m.Species(
                    name="apo",
                    diameter_A=130,
                    symmetry="O",
                    pitch_A=2.5,
                    lowpass_A=10.0,
                    devices=sta_devices.Request(layout=((0,),), vram_mib=5120),
                ),
                420,
                population="source",
                refinement="fit",
                mask="binary",
            )
        return job(
            "m-species",
            m.Species(
                name="subset",
                diameter_A=130,
                symmetry="O",
                pitch_A=2.5,
                lowpass_A=18.0,
                devices=GPU,
            ),
            560,
            population="back-source",
            refinement="back-join",
            mask="back-mask",
            selection="back-pick",
        )
    if label in ("items", "frames"):
        return job(
            "m-weights",
            m.Weights(resolve="items" if label == "items" else "frames", devices=GPU),
            600,
            population="optics" if label == "items" else "reweight",
        )
    if label == "samples":
        return job("m-trajectories", m.Trajectories(samples=2), 300, population="poses")
    previous = {
        "check": "species",
        "first": "check",
        "second": "first",
        "angles": "second",
        "optics": "angles",
        "reweight": "items",
        "poses": "frames",
        "final": "samples",
        "rigid": "check",
        "back-check": "back-species",
    }
    if label in previous:
        full = label in ("optics", "final")
        stage = m.Refine(
            devices=GPU,
            iterations=0 if label in ("check", "back-check") else 1,
            ctf_batch=4,
            ctf_min_resolution_A=30.0,
            image_warp=(6, 4)
            if full or label in ("first", "second", "angles")
            else None,
            particles=label not in ("check", "back-check", "reweight"),
            defocus=full or label in ("first", "second", "rigid"),
            exhaustive=label == "first",
            stage_angles=label in ("angles", "final"),
            magnification=full,
            cs=full,
            zernike3=full,
        )
        return job("m-refine", stage, 1200, population=previous[label])
    if label == "same":
        return job("m-to-relion", Record(), 360, population="check")
    if label == "updated":
        return job("m-warp-source", Record(), 360, population="rigid")
    if label in ("rigid-pick", "back-pick"):
        source = "rigid" if label == "rigid-pick" else "back-join"
        return job(
            "select",
            half_selection(root, ids[source], 32 if source == "rigid" else 16),
            300,
            source=source,
        )
    if label == "fresh":
        return job(
            "warp-extract",
            sta_warp_export.Export(
                representation="warp-stack2d",
                box=104,
                pitch_A=2.5,
                diameter_A=130,
                devices=GPU,
            ),
            1200,
            series="updated",
            particles="rigid-pick",
        )
    if label == "m-reference":
        return job(
            "map-prepare",
            sta_assets.Prepare(
                name=m_maps(root, ids["rigid"])["reference"],
                tool="image_handler",
                values={"lowpass": 40},
                requested_symmetry="O",
                reason="Explicit lowpass of M density for return to RELION",
            ),
            300,
            map="rigid",
        )
    if label in ("fixed", "regenerated"):
        fixed = label == "fixed"
        names = (
            {"reference": relion_map(root, ids["fit"])}
            if fixed
            else {"mask": m_maps(root, ids["rigid"])["mask"]}
        )
        pins = (
            {"data": "same", "reference": "fit"}
            if fixed
            else {"data": "fresh", "reference": "m-reference", "mask": "rigid"}
        )
        return job(
            "relion-refine",
            sta_refine.Refine(
                iterations=1,
                mode="classification",
                diameter_A=130.0,
                symmetry="O",
                names=names,
                options=dict(
                    skip_align=True,
                    random_seed=77104,
                    ini_high=40,
                    zero_mask=True,
                    flatten_solvent=True,
                    pad=2,
                ),
            ),
            900 if fixed else 1800,
            **pins,
        )
    if label == "back-fit":
        return job(
            "relion-refine",
            sta_refine.Refine(
                iterations=2,
                mode="auto",
                ranks=3,
                devices=RANKS,
                diameter_A=130.0,
                symmetry="O",
                names=m_maps(root, ids["rigid"]),
                options=dict(
                    ini_high=40,
                    random_seed=77105,
                    free_gpu_memory=1650.0,
                    pad=2,
                    flatten_solvent=True,
                    zero_mask=True,
                    oversampling=1,
                    healpix_order=2,
                    auto_local_healpix_order=4,
                    offset_range=2.5,
                    offset_step=1.0,
                    low_resol_join_halves=40.0,
                ),
            ),
            1600,
            data="fresh",
            reference="rigid",
        )
    if label == "back-join":
        tree = sta_relion.load(root, ids["back-fit"]).tree
        (file,) = (n for n in tree.files if n.endswith("/run_it002_optimiser.star"))
        return job(
            "relion-continue",
            sta_refine.Restart(
                iterations=3,
                ranks=3,
                devices=RANKS,
                checkpoint=file,
                options={"free_gpu_memory": 1650.0},
                force_converge=True,
            ),
            1500,
            checkpoint="back-fit",
        )
    if label == "back-mask":
        return job(
            "map-prepare",
            sta_assets.Prepare(
                name=relion_map(root, ids["back-join"]),
                tool="mask_create",
                values={"ini_threshold": 0.01},
                requested_symmetry="O",
                reason="Return 104 cubed density, keep the 40-55 A shell above core and exterior, no softening",
            ),
            240,
            map="back-join",
        )
    raise ValueError(f"unknown step {label}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("fit", help="TS_1 RELION O refinement with unfiltered halves")
    parser.add_argument("binary", help="binary mask prepared from that fit")
    parser.add_argument("--route", choices=list(ROUTES), default="tutorial")
    options(parser, "WarpM")
    args = parser.parse_args()
    root = args.project.resolve(strict=True)
    fit = sta_relion.load(root, args.fit)
    recon = fit.provenance.get("series")
    require(
        isinstance(recon, str) and fit.provenance.get("warp_registration"),
        "choose a Warp stack refinement",
    )
    play(
        root,
        ROUTES[args.route],
        recipe,
        dict(recon=str(recon), fit=args.fit, binary=args.binary),
        args,
    )


if __name__ == "__main__":
    main()
