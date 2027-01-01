"""Supply the verified native consumers of earlier WedgeTomo reconstructions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

from . import (
    consumer_metadata,
    recovery,
    relion_star,
    sta_files,
    sta_jobs,
    sta_native,
    sta_relion,
    storage,
)
from . import particles as p
from . import science as s
from .capacity import MIB
from .geometry import require
from .measured import Name, Record
from .recipes import AnalysisRequest, Recipe


class Source(Record):
    operation: Name | None = None
    branch: Name | None = None
    convention: recovery.Convention

    def inspect(
        self, root: Path, revision: str, series: str
    ) -> recovery.Reconstruction:
        return recovery.inspect(
            root,
            revision,
            series,
            operation=self.operation,
            branch=self.branch,
            convention=self.convention,
        )


def _link(root: Path, source: s.Resource, kind: sta_files.Kind) -> sta_files.File:
    """Keep the original project object identity across relocation and cleanup."""
    require(
        source.locator == "portable",
        f"relink missing reconstruction input {source.role}",
    )
    with storage.transaction(root, reading=True) as db:
        row = db.execute(
            "SELECT * FROM artifacts WHERE path=?", (source.path,)
        ).fetchone()
        require(
            row
            and row["sha256"] == source.sha256
            and source.size in (None, row["size"]),
            f"restore registered image {source.path} for {source.role}",
        )
        return sta_files.File(
            revision=row["revision"],
            role=row["role"],
            kind=kind,
            size=row["size"],
            sha256=source.sha256,
        )


def relion(root: Path, c: Recipe, req: AnalysisRequest) -> sta_jobs.Step:
    require(c.pins.keys() == {"reconstruction"}, "pin one source reconstruction")
    spec = Source.model_validate_json(storage.encode(req.settings))
    rev = c.pins["reconstruction"]
    data = spec.inspect(root, rev, req.series)
    out = consumer_metadata.generate(data, "relion")
    table = "global.star"
    header = relion_star.parse(out.files[table].encode())["global"][0]
    frame = sta_relion.frame(header, rev)
    local = header["TomoTiltSeriesStarFile"]
    files = {n: _link(root, r, "view") for n, r in out.images.items()}
    images = sta_files.Tree(files=files)
    require(files.keys().isdisjoint(out.files), "conflicting generated view names")
    history = tuple(action.operation for action in data.history)

    def run(work: sta_files.Work) -> sta_relion.Dataset:
        work.bind(images)
        for name, content in out.files.items():
            (work.path / sta_files.relative(name)).write_text(content)
            work.collect(name, "table")
        return sta_relion.Dataset(
            tree=work.tree,
            origin="WedgeTomo projection ledger",
            tomograms=table,
            frames={data.series: frame},
            history=history,
            detector=sta_relion.Detector(
                prior_dose_weighted=False,
                ctf_corrected=False,
                evidence="Original unweighted project views before tomogram treatment",
            ),
            provenance=dict(
                reconstruction=rev,
                series_table=local,
                branch=data.branch,
                volume=data.sha256,
                projection_ids=list(out.ordered_ids),
                source_ctf=data.ctf.model_dump(mode="json"),
                source_dose=data.dose_weighting.model_dump(mode="json"),
                applied_to="tomogram only",
            ),
            next_operations=("relion-extract",),
        )

    return sta_native.step(
        dict(
            blocked=images.preview(root),
            projection_ids=list(out.ordered_ids),
            image_bytes_shared=sum(i.size for i in files.values()),
            source=spec.model_dump(mode="json"),
            applied=list(history),
            next=["relion-extract"],
        ),
        [],
        run,
        retained=4 * MIB + sum(len(text.encode()) for text in out.files.values()),
    )


@dataclass(frozen=True)
class Target:
    frame: p.Frame
    tree: sta_files.Tree
    native: consumer_metadata.NativeInputs
    source: recovery.Reconstruction

    def bind(self, work: sta_files.Work) -> None:
        from . import sta_io

        work.bind(self.tree)
        for name, content in self.native.files.items():
            (work.path / sta_files.relative(name)).write_text(content)
        if self.source.archive:
            path = work.path / "target.mrc"
            with ZipFile(work.path / "reconstruction.zip") as z:
                key = self.source.volume.asset
                if self.source.operation.startswith("relion."):
                    # RELION Stage 6 archived the directory of the
                    # supervised worker, including its task/ prefix.
                    key = "task/" + key
                require(
                    key in z.namelist(), f"restore tomogram {key} in the native archive"
                )
                with z.open(key) as stream, path.open("xb") as out:
                    while block := stream.read(4 * MIB):
                        work.ctx.check()
                        out.write(block)
            require(
                sta_io.verify(path, work.ctx.check) == self.source.sha256,
                "selected tomogram does not match the reconstruction record",
            )


def pytom(root: Path, revision: str, series: str, spec: Source) -> Target:
    data = spec.inspect(root, revision, series)
    native = consumer_metadata.generate(data, "pytom")
    v = data.volume
    if v.origin_A is None:
        raise ValueError(
            "register the physical location of the first voxel before picking"
        )
    require(
        data.optics.specimen_hand == "positive",
        "register a right-handed tomogram before picking",
    )
    frame = p.Frame(
        series=series,
        reconstruction=revision,
        specimen=series,
        grid_crs=v.shape_xyz,
        pitch_crs_A=v.voxel_A,
        origin_A=v.origin_A,
        specimen_hand=data.optics.specimen_hand,
        evidence="First voxel location and sampling in the WedgeTomo reconstruction ledger",
    )
    if data.archive:
        files = {"reconstruction.zip": _link(root, data.archive, "metadata")}
    else:
        files = {"target.mrc": _link(root, data.inputs[v.asset], "volume")}
    return Target(frame, sta_files.Tree(files=files), native, data)
