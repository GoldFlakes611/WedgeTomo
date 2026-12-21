"""Discovery, eligibility and execution of measured CPU operations via Series."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from . import diagnostics, imports, measured_alignment, measured_readers, recipes, ts1
from .adapter_io import Stage, Step
from .execution import Execution, Product
from .geometry import require
from .measured import Series, read_series
from .recipes import Recipe
from .storage import Record, artifact_path

FIT = "measured-align"


@dataclass(frozen=True)
class Adapter:
    kind: str
    backend: Literal["imod", "relion"]
    version: str
    steps: tuple[Step, ...]

    @property
    def programs(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(step.argv[0] for step in self.steps))

    def discover(self) -> Record:
        return {name: diagnostics.executable(name) for name in self.programs}

    def capability(self) -> Record:
        return {
            "backend": self.backend,
            "version": self.version,
            "cpu_only": True,
            "operation": "align" if self.kind == FIT else "reconstruct",
            "inputs": [ts1.SERIES_PROFILE]
            if self.kind == FIT
            else [ts1.ALIGNED_PROFILE, ts1.EXTERNAL_PROFILE],
            "parameters": recipes.SETTINGS[self.kind]
            .model_validate({})
            .model_dump(mode="json"),
            "executables": list(self.programs),
            "status": "Conditional",
            "limits": "41 included TS_1 views at 10 Å, fixed tilts, no local model, CTF or dose correction",
        }

    def series(self, root: Path, parent: Record) -> Series:
        manifest = artifact_path(root, parent["revision"], "record.json")
        record = read_series(manifest, parent["record_sha256"])
        metadata = parent["metadata"]
        require(
            all(
                metadata.get(k) == v for k, v in imports.series_summary(record).items()
            ),
            "measured catalog and native record differ",
        )
        profile = metadata.get("native_profile")
        if self.kind == FIT:
            require(
                record.fit is None and "alignment" not in record.applied,
                "refusing double alignment",
            )
            require(
                profile == ts1.SERIES_PROFILE == ts1.profile(record),
                "unqualified preparation, use the verified TS_1 41-view CPU preparation",
            )
        elif profile == ts1.ALIGNED_PROFILE:
            require(
                set(parent["pins"]) == {"series"}
                and metadata["inherited_assets"]["revision"] == parent["pins"]["series"]
                and metadata["validation"]["observations"] == 984
                and record.fit is not None
                and record.fit.transforms.sha256 == parent["digests"]["total.xf"]
                and record.fit.diagnostics.sha256 == parent["digests"]["geometry.json"],
                "missing verified alignment evidence",
            )
        else:
            require(
                profile == ts1.EXTERNAL_PROFILE == ts1.profile(record),
                "unqualified alignment, use a verified TS_1 global alignment with aligned pixels",
            )
        aligned = self.kind != FIT
        require(
            record.series_id == "TS_1"
            and len(record.views) == len(record.included) == 41
            and record.coordinates == "right-handed-xyz-centered"
            and record.stack_xy == ((348, 474) if aligned else (454, 324))
            and record.prepared_xy == (454, 324)
            and record.sampling.angpix == 10
            and record.binning == 6
            and record.acquisition.voltage_kv == 300
            and record.acquisition.nominal_axis_deg == -93.5
            and record.acquisition.metadata.sha256 == ts1.MDOC
            and record.gain is not None
            and record.gain.sha256 == ts1.GAIN
            and record.motion is not None
            and record.motion.sha256 == ts1.MOTION
            and record.physical_hand is None
            and record.defocus_hand is None
            and not record.ctf_corrected
            and not record.dose_weighted
            and record.applied
            == (
                ("gain", "motion", "resample", "alignment")
                if aligned
                else ("gain", "motion", "resample")
            )
            and (record.fit is not None) == aligned
            and parent["digests"]["aligned.mrc" if aligned else "stack.mrc"]
            == record.stack.sha256
            and all(
                v.id == f"v{v.acquisition:02}"
                and v.frames == 3
                and v.pre_exposure_e_A2 is not None
                and v.ctf is not None
                for v in record.views
            ),
            "unsupported TS_1 geometry, sampling, metadata, inclusion or corrections",
        )
        return record

    def plan(self, root: Path, inherited: Record, *, launch: bool) -> Record:
        parent = inherited["series" if self.kind == FIT else "alignment"]
        series = self.series(root, parent)
        software = self.discover() if launch else {}
        programs = [
            [software[step.argv[0]]["path"] if launch else step.argv[0], *step.argv[1:]]
            for step in self.steps
        ]
        output = "measured-alignment" if self.kind == FIT else "tomogram"
        metadata = {
            **imports.series_summary(series),
            "source_profile": parent["metadata"]["native_profile"],
            "output_xyz": [348, 474, 41 if self.kind == FIT else 78],
            "eligibility": {"reconstruct": ts1.READERS}
            if self.kind == FIT
            else {"link": "available"},
        }
        return {
            "commands": programs,
            "outputs": [list(step.outputs) for step in self.steps],
            "stdin": [step.stdin for step in self.steps],
            "software": software,
            "inherited": inherited,
            "capability": self.capability(),
            "product": {"kind": output, "metadata": metadata},
        }

    def execute(self, ctx: Execution) -> Product:
        parent = ctx.plan["inherited"]["series" if self.kind == FIT else "alignment"]
        source = self.series(ctx.root, parent)
        stage = Stage(ctx)
        stack = stage.stack(parent, source, aligned=self.kind != FIT)
        if self.kind == FIT:
            product = measured_alignment.run(stage, parent, source, stack)
        else:
            product = measured_readers.run(stage, parent, source, stack, self.backend)
        require(
            self.discover() == ctx.plan["software"],
            "executable changed during measured run",
        )
        return product


ADAPTERS = {
    a.kind: a
    for a in (
        Adapter(FIT, "imod", "5.1.12", measured_alignment.STEPS),
        Adapter("measured-imod", "imod", "5.1.12", measured_readers.IMOD),
        Adapter("measured-relion", "relion", "5.1.1 double", measured_readers.RELION),
    )
}


def resolve(c: Recipe) -> Adapter:
    require(c.kind in ADAPTERS, "unsupported measured backend")
    adapter = ADAPTERS[c.kind]
    require(
        c.effective() == adapter.capability()["parameters"],
        "unsupported scientific method or corrections",
    )
    return adapter
