"""Shared staging primitives for measured adapters. No catalog writes here."""

import hashlib
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import mrcfile
import numpy as np

from . import alignment, reconstruction
from .execution import Execution, Product
from .geometry import Pixels, read_mrc, require
from .measured import Asset, Series
from .readers import fingerprint
from .storage import Record, artifact_path, digest, encode, regular


@dataclass(frozen=True)
class Step:
    argv: tuple[str, ...]
    outputs: tuple[str, ...]
    log: str
    stdin: str | None = None


def angles(series: Series) -> str:
    return "".join(f"{v.effective_deg:.7f}\n" for v in series.views)


def proof(
    plan: Record, kind: str, metadata: Record, hashes: dict[str, str], log: str
) -> str:
    """Bind generated records to the checked native steps before entering publication."""
    payload = encode([plan, kind, metadata, sorted(hashes.items()), log])
    return (
        "\nVerified measured result "
        + hashlib.sha256(payload.encode()).hexdigest()
        + "\n"
    )


def verify_proof(ctx: Execution, product: Product) -> None:
    log = ctx.log_text()
    prefix, sep, suffix = log.rpartition("\nVerified measured result ")
    require(
        sep
        and sep + suffix
        == proof(ctx.plan, product.kind, product.metadata, product.hashes, prefix),
        "measured result or log changed after validation",
    )
    require(
        product.kind == ctx.plan["product"]["kind"]
        and ctx.index == len(ctx.plan["commands"]),
        "incomplete native result",
    )
    require(
        all(
            ctx.receipts[path.relative_to(ctx.directory).as_posix()][-1]
            == product.hashes[role]
            for role, path in product.files.items()
        ),
        "unverified measured artifact",
    )


def transcript(plan: Record, index: int, text: str, hashes: dict[str, str]) -> str:
    return (
        f"\nAttempt {plan['attempt']}\n$ "
        + encode(plan["commands"][index])
        + "\n"
        + text
        + "\nVerified outputs "
        + encode(hashes)
        + "\n"
    )


class Stage:
    """Use exclusive new files. Bind generated inputs before the first child."""

    def __init__(self, ctx: Execution):
        self.ctx = ctx
        self.folder = ctx.directory
        self.files: dict[str, Path] = {}

    def retain(self, name: str, role: str | None = None) -> Asset:
        path = self.folder / name
        key = role or name
        require(key not in self.files, f"duplicate native role {key}")
        fingerprinted = self.ctx.seal(name)
        require(
            self.ctx.receipts.setdefault(name, fingerprinted) == fingerprinted,
            f"changed staged {name}",
        )
        self.files[key] = path
        return Asset(path=key, sha256=fingerprinted[-1])

    def write(self, name: str, text: str) -> Asset:
        with (self.folder / name).open("x", encoding="utf-8") as stream:
            stream.write(text)
        asset = self.retain(name)
        require(
            asset.sha256 == hashlib.sha256(text.encode()).hexdigest(),
            f"changed native control {name}",
        )
        return asset

    def record(self, name: str, data: object) -> Asset:
        return self.write(name, encode(data) + "\n")

    def stack(self, parent: Record, series: Series, aligned: bool) -> Pixels:
        role = "aligned.mrc" if aligned else "stack.mrc"
        origin = artifact_path(self.ctx.root, parent["revision"], role)
        expected = series.stack.sha256
        require(
            regular(origin) and parent["digests"][role] == expected,
            "wrong parent stack identity",
        )
        name = "aligned.mrc" if aligned else "raw.mrc"
        dest = self.folder / name
        with origin.open("rb") as src, dest.open("xb") as out:
            shutil.copyfileobj(src, out)
        require(digest(dest) == expected, "copy differs from the measured stack")
        if self.ctx.plan["capability"]["backend"] == "imod":
            # Only the staged input header carries the nonce. Both readers use
            # the identical canonical stack revision and ordered float samples.
            with mrcfile.open(dest, mode="r+") as m:
                m.header.label[:] = b""
                m.header.label[0] = alignment.label(self.ctx.attempt)
                m.header.nlabl = 1
                stamped = hashlib.sha256(m.header.tobytes())
                stamped.update(memoryview(m.data).cast("B"))
                expected = stamped.hexdigest()
        require(
            self.retain(name).sha256 == expected,
            "changed staged stack header or pixels",
        )
        pixels = read_mrc(dest, (len(series.views), *series.stack_xy[::-1]))
        alignment.check_stats(dest, pixels)
        require(
            all(
                fingerprint(p) == v.plane_sha256
                for p, v in zip(pixels, series.views, strict=True)
            ),
            "wrong measured section identity",
        )
        return pixels

    def image(
        self,
        name: str,
        data: Pixels,
        *,
        stack: bool = False,
        role: str | None = None,
        label: str | None = None,
    ) -> Asset:
        path = self.folder / name
        a = np.ascontiguousarray(data, dtype="<f4")
        with mrcfile.new(path, overwrite=False) as f:
            f.set_data(a)
            if stack:
                f.set_image_stack()
            f.voxel_size = 10.0
            f.header.label[:] = b""
            f.header.nlabl = 0
            if label:
                f.add_label(label)
            expected = hashlib.sha256(f.header.tobytes())
            expected.update(a.data.cast("B"))
        asset = self.retain(name, role)
        require(
            asset.sha256 == expected.hexdigest(), f"changed canonical export {name}"
        )
        with mrcfile.mmap(path) as f:
            require(
                f.data.shape == a.shape
                and f.data.dtype == a.dtype
                and np.array_equal(f.data.view("<u4"), a.view("<u4"))
                and f.voxel_size.tolist() == (10.0, 10.0, 10.0)
                and f.header.origin.tolist() == (0.0, 0.0, 0.0)
                and (f.header.mapc, f.header.mapr, f.header.maps) == (1, 2, 3)
                and f.header.ispg == (0 if stack or a.ndim == 2 else 1),
                f"wrong canonical export {name}",
            )
        return asset

    def perform(self, steps: tuple[Step, ...]) -> dict[str, str]:
        logs = {}
        for step in steps:
            index = self.ctx.index
            plan = self.ctx.plan
            command = plan["commands"][index]
            require(
                command == [plan["software"][step.argv[0]]["path"], *step.argv[1:]]
                and plan["outputs"][index] == list(step.outputs)
                and plan["stdin"][index] == step.stdin,
                "command differs from the qualified adapter",
            )
            self.inventory()
            cursor = len(self.ctx.captured)
            start = int(time.time())
            text = self.ctx.run(self.folder / step.stdin if step.stdin else None)
            end = int(time.time())
            require(
                self.ctx.captured[cursor:].decode(errors="replace")
                == (
                    transcript(
                        plan,
                        index,
                        text,
                        {name: self.ctx.receipts[name][-1] for name in step.outputs},
                    )
                ),
                "native diagnostic or receipt does not match the captured process",
            )
            require(
                text.strip()
                and not any(
                    term in text.upper()
                    for term in (
                        "ERROR:",
                        "FATAL:",
                        "WARNING:",
                        "ABORTED",
                        "SEGMENTATION FAULT",
                    )
                ),
                f"unexpected {step.argv[0]} diagnostic",
            )
            logs[step.log] = text
            self.write(step.log, text)
            for name in step.outputs:
                path = self.folder / name
                status = path.stat()
                require(status.st_size > 0, f"empty output {name}")
                require(
                    start - 1 <= status.st_mtime <= end + 1, f"stale output time {name}"
                )
                if name in ("pre.mrc", "registered.mrc", "volume.mrc"):
                    producer = b"TILT:" if name == "volume.mrc" else b"NEWSTACK:"
                    alignment.check_title(
                        path, self.ctx.attempt, producer, (start, end)
                    )
                if name == "tomograms/rec_TS_1.mrc":
                    reconstruction.relion_title(path, (start, end))
                self.retain(
                    name,
                    "native-relion.mrc"
                    if name.startswith("tomograms/")
                    else "native-imod.mrc"
                    if name == "volume.mrc"
                    else name,
                )
        return logs

    def inventory(self) -> None:
        files: set[Path] = set()
        for entry in self.folder.rglob("*"):
            require(not entry.is_symlink(), "unsafe native symlink")
            if entry.is_file():
                files.add(entry)
            else:
                require(
                    entry == self.folder / "tomograms" and entry.is_dir(),
                    "unexpected native directory",
                )
        require(
            files == {*self.files.values(), self.folder / "run.log"},
            "unexpected native staging files",
        )

    def complete(self, kind: str, metadata: Record) -> Product:
        self.inventory()
        self.ctx.check_receipts()
        product = Product(kind, metadata, self.files.copy())
        require(
            all(
                digest(file) == product.hashes[role]
                for role, file in self.files.items()
            ),
            "output changed after validation",
        )
        self.ctx.append(
            proof(
                self.ctx.plan,
                product.kind,
                product.metadata,
                product.hashes,
                self.ctx.log_text(),
            ).encode()
        )
        verify_proof(self.ctx, product)
        return product
