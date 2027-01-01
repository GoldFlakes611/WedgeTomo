"""Verify intake streams against explicit ledger positions and detector evidence."""

import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

import numpy as np

from . import entry, falcon, maps, pixelio, snapshot
from . import science as s
from .geometry import require
from .measured import Asset

MANIFEST = "intake.json"
HISTOGRAM = "counts.mrc"


def movie_name(source: entry.Movies, index: int) -> str:
    extension = "tif" if source.encoding == "tiff-lzw-u16" else "mrc"
    return f"movie-{index:04}.{extension}"


def image_name(index: int) -> str:
    return f"view-{index:04}.mrc"


def files(data: entry.Request) -> dict[str, s.Resource]:
    result: dict[str, s.Resource] = {}

    def add(asset: Asset, role: str, kind: str, branch: str = "unweighted") -> None:
        result[role] = s.Resource.model_validate(
            {**asset.model_dump(), "role": role, "kind": kind, "branch": branch}
        )

    item = data.source
    if isinstance(item, entry.Eer):
        add(item.file, "movie.eer", "movie", "original")
    elif isinstance(item, entry.Movies):
        for i, row in enumerate(item.movies):
            add(row.file, movie_name(item, i), "movie", "original")
        if item.gain:
            add(item.gain.file, "gain.mrc", "gain", "original")
        require(
            len({a.sha256 for a in result.values()}) == len(result),
            "duplicate movie or gain pixels",
        )
    elif isinstance(item, entry.Views):
        require(
            len({i.file.sha256 for i in item.images}) == len(item.images),
            "duplicate corrected view files",
        )
        for i, image in enumerate(item.images):
            add(image.file, image_name(i), "view")
    elif isinstance(item, entry.Unaligned | entry.Fitted):
        add(item.file, "stack.mrc", "stack")
    elif isinstance(item, entry.Resampled):
        add(item.file, "aligned.mrc", "aligned")
    else:
        add(item.file, "volume.mrc", "volume", "unknown")
        if item.projections:
            add(item.projections.file, "aligned.mrc", "aligned")
    if data.native:
        for index, companion in enumerate(data.native.files):
            calibrated = (
                data.native.profile == "warp-motion-2.0.0dev41"
                and companion.path.split("/")[-2:-1] == ["movies"]
            )
            add(
                companion,
                data.native.role(index),
                "movie" if calibrated else "native",
                "unweighted" if calibrated else "unknown",
            )
    require(
        len({a.path for a in result.values()}) == len(result),
        "duplicate asset identity",
    )
    return result


def frames(
    stream: BinaryIO,
    encoding: entry.Encoding,
    xy: pixelio.XY,
    count: int,
    pitch_A: float,
) -> Iterator[pixelio.Plane]:
    if encoding == "tiff-lzw-u16":
        return pixelio.tiff_planes(stream, xy, count)
    return pixelio.mrc_planes(stream, xy, count, pitch_A)


def calibration(
    stream: BinaryIO, xy: pixelio.XY, pitch_A: float, gain: s.Gain, expected: str
) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]]:
    shape = (xy[1], xy[0]) if gain.transpose else xy
    image = next(pixelio.mrc_planes(stream, shape, 1, pitch_A))
    adjusted = image.T if gain.transpose else image
    adjusted = adjusted[:, ::-1] if gain.flip_x else adjusted
    adjusted = adjusted[::-1, :] if gain.flip_y else adjusted
    require(
        pixelio.plane_sha256(adjusted) == expected,
        "oriented gain digest disagrees with calibration",
    )
    return pixelio.gain_map(image, xy, gain)


def _check_split(
    root: Path,
    item: entry.Views,
    index: int,
    image: pixelio.Plane,
    native: entry.Native,
    sources: dict[str, s.Resource],
) -> None:
    """Check conservation once on input. Read only two short strips at a time."""
    from . import native_input

    files = native_input.Files(native, root, sources)
    name = Path(item.images[index].file.path).name
    width, height = item.xy
    peak = max(abs(float(np.min(image))), abs(float(np.max(image))))
    with (
        snapshot.open_asset(root, files.resource("even/" + name)) as even,
        snapshot.open_asset(root, files.resource("odd/" + name)) as odd,
    ):
        for stream in (even, odd):
            pixelio.mrc_header(stream, item.xy, 1, item.pitch_A)
        for y in range(0, height, 64):
            block = image[y : y + 64].ravel()
            offset = 1024 + y * width * 4
            size = block.size * 4
            total = np.frombuffer(pixelio.read_at(even, offset, size), "<f4").astype(
                np.float64
            )
            total += np.frombuffer(pixelio.read_at(odd, offset, size), "<f4")
            total -= block
            require(
                np.abs(total).max() <= 5.0e-7 * peak,
                f"RELION halves do not sum to full image {name}",
            )


def inspect(
    root: Path, document: entry.Request, sources: dict[str, s.Resource], *, pixels: bool
) -> maps.Density | None:
    """Check all input hashes on each use. Decode the raw inputs at preflight."""
    density = None
    item = document.source
    for role, asset in sources.items():
        with snapshot.open_asset(root, asset) as stream:
            hasher = hashlib.sha256()
            while chunk := stream.read(1048576):
                hasher.update(chunk)
            require(
                hasher.hexdigest() == asset.sha256,
                f"intake digest mismatch for {role}",
            )
            if role.startswith("native-"):
                continue
            if isinstance(item, entry.Eer):
                falcon.layout(stream, item.expected_frames)
            elif asset.kind == "volume" and isinstance(item, entry.Volume):
                density = maps.inspect_stream(
                    stream,
                    mask=False,
                    preserve_pitch=True,
                    angpix=item.pitch_A,
                    origin_A=item.origin_A,
                )
                require(density.grid.shape_xyz == item.shape_xyz, "map shape mismatch")
            elif pixels:
                if isinstance(item, entry.Movies):
                    if role == "gain.mrc":
                        assert item.gain
                        calibration(
                            stream,
                            item.xy,
                            item.pitch_A,
                            item.gain.convention(),
                            item.gain.oriented_sha256,
                        )
                    else:
                        i = int(role[6:10])
                        count = item.movies[i].frames
                        for plane in frames(
                            stream, item.encoding, item.xy, count, item.pitch_A
                        ):
                            require(
                                plane.shape == item.xy[::-1],
                                "decoded movie shape disagreement",
                            )
                elif isinstance(item, entry.Views):
                    i = int(role[5:9])
                    image = next(pixelio.mrc_planes(stream, item.xy, 1, item.pitch_A))
                    require(
                        pixelio.plane_sha256(image) == item.images[i].plane_sha256,
                        "corrected view pixel mismatch",
                    )
                    if (
                        document.native
                        and document.native.profile
                        == "relion-projections-5.1.1-e7823d2"
                        and len(document.native.files) > 2
                        and not item.views[i].exclusion
                    ):
                        _check_split(root, item, i, image, document.native, sources)
                    del image
                else:
                    stack = item.projections if isinstance(item, entry.Volume) else item
                    assert stack
                    planes = pixelio.mrc_planes(
                        stream, stack.xy, len(stack.planes), stack.pitch_A
                    )
                    for row, plane in zip(stack.planes, planes, strict=True):
                        require(
                            pixelio.plane_sha256(plane) == row.sha256,
                            "stack section digest disagrees with view mapping",
                        )
    return density
