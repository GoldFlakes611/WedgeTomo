"""Build and capability records for additional project-native operations."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .profiles import Profile

# Ordered command sets. A runtime must identify every program the job can call.
TOOLS = {
    "imod.beadtrack": ("point2model", "beadtrack", "model2point", "tiltalign"),
    "imod.bead-reconstruct": ("newstack", "tilt"),
    "imod.alignframes": ("alignframes",),
    "imod.ctfplotter": ("ctfplotter",),
    "imod.ctfphaseflip": ("ctfphaseflip",),
    "imod.mtffilter": ("mtffilter",),
}
IMOD = frozenset(TOOLS)
AT_FIT = "aretomo3.fit"
AT_RECONSTRUCT = "aretomo3.reconstruct"
AT_MOVIES = "aretomo3.movies"
ARETOMO = (AT_FIT, AT_RECONSTRUCT, AT_MOVIES)
TOOLS.update({key: ("AreTomo3",) for key in ARETOMO})
KEYS = frozenset(TOOLS)
EXECUTABLES = {
    "point2model": "80a08d4a9bd658c3f808ed88fe6465e71bce7f2af42ed25bf8ed766fe72bf55c",
    "beadtrack": "4a411193f90a380ca5f1e205c283e252dd5c4df04419a0f0b86fa277be8f697c",
    "model2point": "928d172c4bbbcba53bbe8dd08bea353d2d682deeb8e1f6528edc758af58b35f1",
    "tiltalign": "e1688b67d57967a6377580b0ea3f89de8a32b6ee6401c2c37472838b28a8d022",
    "newstack": "44c5bbc2b1def3888257bf8209df5385b63e18a56c094aaf3fccd30173fdc7c3",
    "tilt": "aaec5ca8547d87e99c818dc507f1f1b2142c6cbf3cd47ba6774525f78b1d541d",
    "alignframes": "4fef5626d74622caba9c7a4b9d17f80b4cd883ee4267ca103b8454b457d3b788",
    "ctfplotter": "9811de0b39125eb5150008a875ac30aaef3fe46b64e680a8c411b899f4ee2f02",
    "ctfphaseflip": "bade4326395585e0fef33162db31dc5f04ebbaabeff1742ab3e508d2bdc6c217",
    "mtffilter": "7bacc0eb5c016bdee73376f169dbf5f1aa14e736901e78a01046758a4443978a",
}
AUTODOC = {
    "point2model": "7383d2a07a42920fb36cbdd7aed8f3c3dba82f14aaf2a1602c42d70ab557abae",
    "beadtrack": "62a9e1bd9454835dbb9419b4b7e4a4953b01c0cd4e3a6508eccd92f66a426394",
    "model2point": "f436257f0bfb8cd9eb6569f68ad26d584ceb020d3430cfea471eed3827e71404",
    "tiltalign": "84133026b36442ab6d9074859a441b6f328df343352f5f344962fbe85ff892be",
    "newstack": "90510685e9c2b43938049c753ccbac66054c599459a9afdfe19face955fcaf65",
    "tilt": "69cc5cec89d49a996d5b668e091e29171f270aadf367877d79f80edba1e6f9d6",
    "alignframes": "8992dfc0ef3ea9dd1eec4bf7ebdcfee31f552811f8d0dd55f00f409de4fa108f",
    "ctfplotter": "851add2e1728c3aedc4fe12f905c8abe6bf951741871ffb85596ae4a495e1237",
    "ctfphaseflip": "6ed7e4f658547339feac1f7b50f5acbc94b04343cb74f5f8c0dac601e512251a",
    "mtffilter": "56a4885333fd5b5788f6c871d69b8edfc1d8306244067d31e1a904b1e6ab2442",
}


def products(key: str) -> tuple[str, str]:
    stem = key.replace(".", "-")
    return (stem + ".json", stem + ".zip")


def roles(key: str) -> tuple[str, ...]:
    if key in ARETOMO:
        from . import cuda_events

        return (*products(key), *cuda_events.artifacts(key, 1))
    return products(key)


def _aretomo() -> tuple[Profile, ...]:
    from .profiles import ARETOMO as binaries
    from .profiles import GPU, READY, Profile

    definitions = (
        (
            AT_FIT,
            "series",
            "Fit",
            "Fit global or local geometry and CTF and reconstruct. Use the original full and split Warp sums.",
        ),
        (
            AT_RECONSTRUCT,
            "series",
            "Reconstruct",
            "Reconstruct from the same original stacks and an exact saved ALN and CTF pair. No realignment.",
        ),
        (
            AT_MOVIES,
            "movies",
            "Movies",
            "Motion-correct calibrated TIFF movies, estimate CTF, fit geometry and reconstruct in one process.",
        ),
    )
    return tuple(
        Profile(
            key,
            "native-result",
            "AreTomo3",
            "2.2.2",
            GPU,
            role,
            "aretomo_jobs." + model,
            roles(key),
            scope,
            "docs/stages/stage-6/aretomo.md",
            READY,
            binaries=binaries,
            memory_mib=3072,
            vram_mib=3072,
            coupled=True,
        )
        for key, role, model, scope in definitions
    )


def profiles() -> tuple[Profile, ...]:
    from .profiles import CPU, IMOD_RELEASE, READY, Binary, Profile

    definitions = (
        (
            "imod.beadtrack",
            "tiltalign",
            "series",
            "imod_beads.Options",
            "Seeded bead tracking on a native unaligned stack with global or local tiltalign models. Preserve omitted sections.",
        ),
        (
            "imod.bead-reconstruct",
            "tilt",
            "series",
            "imod_jobs.Reconstruction",
            "Reuse the stored bead solution and original detector stack. Apply global geometry and the saved local model without fitting.",
        ),
        (
            "imod.alignframes",
            "alignframes",
            "movies",
            "imod_optics.Options",
            "One identified movie at native sampling. Preserve motion estimates and native sums.",
        ),
        (
            "imod.ctfplotter",
            "ctfplotter",
            "series",
            "imod_optics.Options",
            "Batch headless power-spectrum fitting on the original stack. Estimated defocus does not change image pixels.",
        ),
        (
            "imod.ctfphaseflip",
            "ctfphaseflip",
            "series",
            "imod_optics.Options",
            "Phase flip using specified per-section defocus and known detector calibration.",
        ),
        (
            "imod.mtffilter",
            "mtffilter",
            "series",
            "imod_optics.Options",
            "Dose filtering with the original per-view exposure and prior dose in section order.",
        ),
    )
    return (
        tuple(
            Profile(
                key,
                "native-result",
                producer,
                IMOD_RELEASE,
                CPU,
                role,
                model,
                products(key),
                scope,
                "docs/stages/stage-6/imod.md",
                READY,
                binaries=tuple(
                    Binary(name=t, sha256=EXECUTABLES[t]) for t in TOOLS[key]
                ),
                memory_mib=1536,
                coupled=len(TOOLS[key]) > 1,
            )
            for key, producer, role, model, scope in definitions
        )
        + _aretomo()
    )
