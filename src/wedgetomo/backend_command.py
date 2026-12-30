"""Render typed native controls offline without launching a process."""

from . import (
    aretomo_options,
    backend_settings,
    imod_options,
    relion_options,
    warp_options,
)


def render(
    settings: backend_settings.Settings,
) -> (
    imod_options.Invocation
    | aretomo_options.Invocation
    | warp_options.Invocation
    | relion_options.Invocation
):
    """Return argument and input boundaries for the pinned engine's own parser."""
    settings = backend_settings.Settings.model_validate(settings)
    if settings.package == "IMOD":
        return imod_options.compile(settings)
    if settings.package == "AreTomo3":
        return aretomo_options.compile(settings)
    if settings.package == "WarpTools":
        return warp_options.compile(settings)
    if settings.package == "RELION":
        return relion_options.compile(settings)
    raise ValueError("no native command renderer for this package")
