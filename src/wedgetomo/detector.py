"""Typed offline detector preview, inspection and explicit count export."""

import hashlib
import os
import tempfile
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Literal

from . import (
    capacity,
    events,
    falcon,
    mrc2014,
    serialem,
    snapshot,
    streaming,
    tiff_raster,
)
from . import detector_pixels as pix
from .bundle import parse_json
from .detector_records import Request as Request
from .geometry import require
from .measured import Asset, Name, Record
from .pixelio import Samples
from .science import Resource

MAX_TEXT = 8 * streaming.MIB


class Preview(Record):
    format: Literal["wedge.detector-preview/1"] = "wedge.detector-preview/1"
    request: Request
    header: pix.Header | events.Plan
    gain_header: pix.Header | None
    association: serialem.Association | None
    space: streaming.Cost
    output: str | None
    verified_pixels: Literal[False] = False


class Report(Record):
    format: Literal["wedge.detector-report/1"] = "wedge.detector-report/1"
    plan: Preview
    planes: tuple[pix.Plane, ...]
    render: events.Render | None
    gain: pix.GainResult | None
    limits: tuple[Name, ...]
    verified_pixels: Literal[True] = True


class Progress(Record):
    format: Literal["wedge.detector-progress/1"] = "wedge.detector-progress/1"
    completed: int
    total: int
    unit: Literal["plane", "group", "frame"]


class Cancelled(ValueError):
    """The caller requested cancellation before publication."""


def load(path: Path) -> Request:
    asset = Resource(
        path=path.name, role="detector.json", kind="metadata", sha256="0" * 64
    )
    with snapshot.open_asset(path.parent, asset) as stream:
        raw = stream.read(MAX_TEXT + 1)
    require(len(raw) <= MAX_TEXT, "detector request exceeds 8 MiB")
    try:
        parse_json(raw.decode("utf-8"))
        return Request.model_validate_json(raw)
    except RecursionError as exc:
        raise ValueError("excessive detector request nesting") from exc


def _resource(asset: Asset) -> Resource:
    return Resource(
        path=asset.path, sha256=asset.sha256, role="detector input", kind="native"
    )


def _verify(file: BinaryIO, asset: Asset, monitor: streaming.Monitor) -> None:
    file.seek(0)
    digest = hashlib.sha256()
    while block := file.read(capacity.CHUNK):
        monitor.poll()
        digest.update(block)
    require(
        digest.hexdigest() == asset.sha256,
        f"detector asset digest changed: {asset.path}",
    )


def _raster(file: BinaryIO, encoding: str, role: mrc2014.Role, n: int) -> pix.Raster:
    if encoding == "tiff":
        return tiff_raster.read_header(file, n, gain=role == "gain")
    info = mrc2014.read_header(file, role)
    require(info.dimensions_crs[2] == n, "MRC section count contradicts request")
    return info


def _join(
    spec: Request, header: mrc2014.Header | None, doc: serialem.Association | None
) -> None:
    if header is None:
        return
    if spec.sampling is not None:
        pitch = spec.sampling.angpix
        require(
            all(serialem.close_pitch(p, pitch) for p in header.pitch_xyz_A[:2]),
            "declared sampling contradicts MRC pixel spacing",
        )
    if spec.calibration is not None:
        require(
            header.axes_crs == (1, 2, 3) and header.first_xyz_A == (0.0, 0.0, 0.0),
            "unsupported gain registration on shifted or permuted images",
        )
    tilts = header.extended.section_tilts_deg if header.extended else None
    if tilts is None or spec.role != "views":
        return
    for section, tilt in enumerate(tilts):
        if spec.views is not None:
            require(
                abs(spec.views[section].tilt_deg - tilt) <= 0.0050000001,
                f"view tilt contradicts extended header at section {section}",
            )
        if doc is not None:
            require(
                abs(doc.matched[section].tilt_deg - tilt) <= 0.0050000001,
                f"MDOC tilt contradicts extended header at section {section}",
            )


@dataclass
class _Inspection:
    preview: Preview
    source: BinaryIO
    layout: pix.Raster | falcon.Layout
    gain: pix.Raster | None
    inputs: dict[str, BinaryIO]

    @classmethod
    def prepare(
        cls,
        stack: ExitStack,
        spec: Request,
        root: Path,
        output: Path | None,
        scratch: Path | None,
    ) -> "_Inspection":
        spec = Request.model_validate(spec)
        directory = (scratch or Path(tempfile.gettempdir())).resolve(strict=True)
        retained = temporary = 0
        if output is not None:
            require(spec.role == "events", "count export requires an EER source")
            require(not os.path.lexists(output), f"output already exists: {output}")
            directory = output.parent.resolve(strict=True)
            require(
                scratch is None or directory == scratch.resolve(strict=True),
                "use one directory for count output and scratch",
            )
        require(directory.is_dir(), "expected a scratch directory")
        inputs = {
            a.path: stack.enter_context(snapshot.open_asset(root, _resource(a)))
            for a in spec.assets()
        }
        size = sum(os.fstat(f.fileno()).st_size for f in inputs.values())
        source = inputs[spec.file.path]
        layout: pix.Raster | falcon.Layout
        description: pix.Header | events.Plan
        if spec.role == "events":
            assert spec.selection is not None and spec.sampling is not None
            falcon.decoder()
            layout = falcon.layout(source, spec.frames)
            description = events.plan(layout, spec.selection, spec.sampling.angpix)
            temporary = description.scratch
            if output is not None:
                description.mrc()
                retained = description.output_size
            xy = falcon.XY
        else:
            layout = _raster(source, spec.encoding, spec.role, spec.frames)
            description = pix.describe(layout)
            xy = pix.shape(description)
        gain = None
        calibration = spec.calibration
        if calibration is not None:
            if isinstance(layout, falcon.Layout):
                require(
                    PurePosixPath(calibration.file.path).name
                    == layout.header.gain_basename,
                    "gain basename contradicts the EER reference",
                )
            gain = _raster(
                inputs[calibration.file.path], calibration.encoding, "gain", 1
            )
            pix.check_shape(calibration, pix.describe(gain), xy)
        header = layout if isinstance(layout, mrc2014.Header) else None
        association = None
        if spec.mdoc is not None:
            raw = inputs[spec.mdoc.path].read(MAX_TEXT + 1)
            require(len(raw) <= MAX_TEXT, "detector MDOC exceeds 8 MiB")
            association = serialem.associate(spec, raw.decode("utf-8-sig"), header)
        _join(spec, header, association)
        preview = Preview(
            request=spec,
            header=description,
            gain_header=pix.describe(gain) if gain is not None else None,
            association=association,
            space=streaming.estimate(size, temporary, retained, directory),
            output=str(output) if output is not None else None,
        )
        return cls(preview, source, layout, gain, inputs)

    def measure(
        self,
        monitor: streaming.Monitor,
        out: BinaryIO | None,
        observe: pix.Observer | None,
        progress: Callable[[Progress], None] | None,
    ) -> Report:
        plan = self.preview
        spec = plan.request
        for asset in spec.assets():
            _verify(self.inputs[asset.path], asset, monitor)
        header = plan.header
        factor = 1
        total = spec.frames
        if isinstance(header, events.Plan):
            xy = (header.side, header.side)
            factor = header.selection.factor
            total = len(header.timeline.groups)
        else:
            xy = pix.shape(header)
        correct = None
        if spec.calibration is not None:
            assert self.gain is not None
            ref = pix.Correction.load(
                self.inputs[spec.calibration.file.path],
                self.gain,
                spec.calibration,
                monitor,
            )
            correct = pix.Calibrator(ref, factor, monitor, observe, xy)

        def consume(index: int, row: int, data: Samples) -> None:
            if correct is not None:
                correct(index, row, data)
            elif observe is not None:
                observe(index, row, data)
            if progress is not None and row + len(data) == xy[1]:
                progress(
                    Progress(
                        completed=index + 1,
                        total=total,
                        unit="group" if spec.role == "events" else "plane",
                    )
                )

        limits = list(plan.association.warnings) if plan.association else []
        planes: tuple[pix.Plane, ...] = ()
        rendered = None
        if isinstance(self.layout, falcon.Layout):
            assert isinstance(header, events.Plan)

            def decoded(completed: int) -> None:
                if progress is not None and (
                    completed % 32 == 0 or completed == spec.frames
                ):
                    progress(
                        Progress(completed=completed, total=spec.frames, unit="frame")
                    )

            rendered = events.render(
                self.source,
                self.layout,
                header,
                monitor,
                output=out,
                observe=consume,
                frame_read=decoded,
            )
            limits.append(
                "stored electron counts are uncalibrated and have no tilt assignment"
            )
            if header.timeline.frame_doses_e_A2 is None:
                limits.append("no allocation of dose to original frames")
        else:
            planes = pix.measure(
                self.source, self.layout, spec.frames, monitor, consume
            )
            if spec.role == "views":
                if spec.views is None:
                    limits.append("no explicit view and exclusion ledger")
                for plane in planes:
                    if spec.views is not None:
                        require(
                            plane.sha256 == spec.views[plane.index].plane_sha256,
                            f"wrong plane for view {spec.views[plane.index].id}",
                        )
                    if plan.association is not None:
                        plan.association.matched[plane.index].check_statistics(
                            plane.minimum, plane.maximum, plane.mean
                        )
            if spec.role == "gain" and planes[0].nonpositive:
                limits.append("nonpositive gain samples, no supported defect treatment")
        if spec.role in ("movie", "events"):
            if spec.gain_state == "unknown":
                limits.append("unknown prior gain correction")
            elif spec.gain_state == "uncorrected" and correct is None:
                limits.append("no gain reference applied")
            if spec.defect_state in ("unknown", "reported"):
                limits.append("unresolved detector defects")
        monitor.poll(force=True)
        return Report(
            plan=plan,
            planes=planes,
            render=rendered,
            gain=correct.result() if correct is not None else None,
            limits=tuple(limits),
        )


def preview(
    request: Request,
    assets: Path,
    *,
    output: Path | None = None,
    scratch: Path | None = None,
) -> Preview:
    """Read headers and sidecar text only. Never hash or decode a movie on preview."""
    with ExitStack() as inputs:
        return _Inspection.prepare(inputs, request, assets, output, scratch).preview


def inspect(
    request: Request,
    assets: Path,
    *,
    output: Path | None = None,
    scratch: Path | None = None,
    cancelled: Callable[[], bool] | None = None,
    observe: pix.Observer | None = None,
    progress: Callable[[Progress], None] | None = None,
) -> Report:
    """Check every source and sample before optional publication.

    The observer receives the zero-based plane, starting row and a read-only
    band, calibrated if requested. It must consume the band before returning.
    Observations are provisional until this service returns a complete report.
    """

    def check() -> None:
        if cancelled is not None and cancelled():
            raise Cancelled("detector inspection cancelled")

    check()
    # Close and check the inputs before the outer context finalizes publication.
    with ExitStack() as session, ExitStack() as inputs:
        task = _Inspection.prepare(inputs, request, assets, output, scratch)
        monitor = streaming.Monitor(task.preview.space, check)
        session.enter_context(monitor.reserve())
        target = session.enter_context(monitor.publication(output))
        result = task.measure(monitor, target, observe, progress)
        for key, file in task.inputs.items():
            require(
                snapshot._unchanged(os.fstat(file.fileno()), (assets / key).stat()),
                f"source path changed during inspection: {key}",
            )
        return result
