"""Strict strip-based detector TIFF. Never apply a display orientation on read."""

import os
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from typing import BinaryIO, Literal

import numpy as np

from . import pixelio, tiff
from .geometry import require
from .measured import XY, Record
from .pixelio import Samples


class Header(Record):
    format: Literal["wedge.tiff/1"] = "wedge.tiff/1"
    bigtiff: bool
    byte_order: Literal["<", ">"]
    xy: XY
    frames: int
    scalar: Literal["u1", "u2", "f4"]
    compression: Literal["LZW", "none"]
    predictor: int
    orientation: int
    axes: Literal["stored-column,row"] = "stored-column,row"
    strips_per_frame: tuple[int, ...]


@dataclass(frozen=True)
class _Page:
    rows: int
    offsets: tuple[int, ...]
    sizes: tuple[int, ...]


@dataclass(frozen=True)
class Layout:
    header: Header
    pages: tuple[_Page, ...]

    def bands(self, stream: BinaryIO, section: int) -> Iterator[tuple[int, Samples]]:
        """Decode a complete strip at a time. Return samples in stored order."""
        header = self.header
        require(0 <= section < header.frames, "missing TIFF page")
        w, h = header.xy
        page = self.pages[section]
        dtype = np.dtype(header.byte_order + header.scalar)
        little = dtype.newbyteorder("<")
        codec = pixelio.library("imagecodecs") if header.compression == "LZW" else None
        for index, (offset, n) in enumerate(zip(page.offsets, page.sizes, strict=True)):
            row = index * page.rows
            length = min(h - row, page.rows) * w * dtype.itemsize
            data = pixelio.read_at(stream, offset, n)
            if codec is not None:
                try:
                    data = codec.lzw_decode(
                        pixelio._strip(data), out=length + dtype.itemsize
                    )
                except (RuntimeError, OverflowError) as exc:
                    raise ValueError(f"invalid TIFF strip on page {section}") from exc
            require(len(data) == length, "TIFF strip has the wrong decoded length")
            part = np.frombuffer(data, dtype=dtype).reshape(-1, w)
            if header.predictor == 2:
                # Horizontal differencing wraps at the native sample precision.
                part = np.cumsum(part, axis=1, dtype=little)
            else:
                part = part.astype(little, copy=False)
            require(np.isfinite(part).all(), "nonfinite gain sample")
            yield row, part


def read_header(stream: BinaryIO, frames: int, *, gain: bool = False) -> Layout:
    """Check the entire page chain, layout and strips without decoding the movie."""
    require(
        1 <= frames <= pixelio.MAX_PLANES and (not gain or frames == 1),
        "invalid TIFF frame count",
    )
    size = os.fstat(stream.fileno()).st_size
    reserved = tiff.regions(stream, size, frames, "gain" if gain else "detector")
    tf = pixelio.library("tifffile")
    pages = []
    stream.seek(0)
    try:
        with tf.TiffFile(stream, name="detector.tif") as file:
            require(len(file.pages) == frames, "wrong number of TIFF pages")
            info = file.pages[0]
            require(len(info.shape) == 2, "expected a grayscale detector frame")
            xy = (int(info.shape[1]), int(info.shape[0]))
            pixelio.bounds(xy, frames)
            dtype = np.dtype(info.dtype)
            compression = int(info.compression)
            predictor = int(info.predictor)
            orientation = int(info.tags.valueof(274, 1))
            scalar = dtype.kind + str(dtype.itemsize)
            if gain:
                require(
                    scalar == "f4" and predictor == 1 and orientation in (1, 2),
                    "unsupported gain TIFF",
                )
            else:
                require(
                    scalar in ("u1", "u2") and orientation == 1,
                    "expected unsigned detector samples in stored orientation",
                )
            require(
                compression in (1, 5)
                and (predictor == 1 or (predictor == 2 and compression == 5)),
                "unsupported TIFF compression or predictor",
            )
            if compression == 5:
                require(
                    pixelio.library("imagecodecs").LZW.available,
                    "unavailable LZW codec",
                )
            for i, page in enumerate(file.pages):
                require(
                    page.index == i
                    and page.shape == xy[::-1]
                    and page.dtype == dtype
                    and page.compression == compression
                    and page.predictor == predictor
                    and page.photometric == 1
                    and page.samplesperpixel == 1
                    and page.tags.valueof(274, 1) == orientation
                    and page.tags.valueof(254, 0) == 0
                    and not page.is_tiled
                    and not page.subifds
                    and not page.extrasamples,
                    "mixed or unsupported TIFF frame layout",
                )
                row = int(page.rowsperstrip)
                offsets = tuple(page.dataoffsets)
                lengths = tuple(page.databytecounts)
                tiff.strips(
                    reserved,
                    size,
                    xy,
                    row,
                    compression == 1,
                    offsets,
                    lengths,
                    bytes_per_sample=dtype.itemsize,
                )
                for j, n in enumerate(lengths):
                    volume = min(row, xy[1] - j * row) * xy[0] * dtype.itemsize
                    require(
                        n <= 2 * volume + 4096
                        and volume <= 64 * 1024**2
                        and n <= 64 * 1024**2,
                        "oversized TIFF strip",
                    )
                pages.append(_Page(row, offsets, lengths))
            tiff.disjoint(reserved)
            header = Header(
                bigtiff=bool(file.is_bigtiff),
                byte_order=file.byteorder,
                xy=xy,
                frames=frames,
                scalar=scalar,
                compression="LZW" if compression == 5 else "none",
                predictor=predictor,
                orientation=orientation,
                strips_per_frame=tuple(len(p.offsets) for p in pages),
            )
            return Layout(header, tuple(pages))
    except (
        TypeError,
        IndexError,
        RuntimeError,
        KeyError,
        struct.error,
        OverflowError,
    ) as exc:
        raise ValueError("invalid TIFF stream") from exc
