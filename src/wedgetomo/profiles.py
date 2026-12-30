"""Directional conversion profiles shared by the service, CLI and compatibility guide."""

import hashlib
import os
import platform
import shutil
import sys
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import Annotated, Literal, Self

import numpy as np
import pydantic
from pydantic import Field, model_validator

from . import __version__, _loaded_sources, _source_inventory, native_profiles
from .geometry import require
from .measured import Name, Record, Sha
from .science import Setting, Verdict
from .storage import Record as Document
from .storage import digest, encode

CPU = "cpu"
GPU = "cuda"
READY: Verdict = "fully-supported"
TILT_KEYS = frozenset({"imod.tilt", "imod.tilt-gpu"})
WARP_KEYS = frozenset({"warp.motion", "warp.ctf"})
GLOBAL_KEYS = frozenset({"imod.patch", "aretomo3.global"})
TILT_SERIES = frozenset({"warp.import", "warp.reconstruct"})
WARP_GPU = WARP_KEYS | {"warp.reconstruct", *native_profiles.WARP}
LOCAL_GPU = WARP_GPU | {
    "imod.tilt-gpu",
    "aretomo3.global",
    *native_profiles.RELION_GPU,
    *native_profiles.ARETOMO,
}
UNKNOWN = "unverified"
NO = "unsupported"


class Coordinates(Record):
    direction: Literal["forward", "inverse"] = "forward"
    points_px: list[list[Annotated[float, Field(ge=-1e7, le=1e7)]]] = Field(
        default_factory=lambda: [[0.0, 0.0]],
        min_length=1,
        max_length=256,
        description="Pairs of zero-based column and row indices in pixels",
    )

    @model_validator(mode="after")
    def pairs(self) -> Self:
        require(all(len(x) == 2 for x in self.points_px), "expected pixel pairs")
        return self


class RigidTable(Record):
    direction: Literal["forward"] = "forward"
    units: Literal["Å"] = "Å"


class Exclusions(Record):
    ids: list[Name] = Field(min_length=1, max_length=100000)
    reason: Name

    @model_validator(mode="after")
    def identities(self) -> Self:
        require(len(self.ids) == len(set(self.ids)), "duplicate exclusion")
        Setting(name="reason", value=self.reason)
        Setting(name="ids", value=tuple(self.ids))
        return self


class Integration(Record):
    gain: Literal["declared"] = "declared"
    binning: int = Field(
        default=1, ge=1, le=8, description="Integer side length of each area sum"
    )


class Assembly(Record):
    order: Literal["included"] = "included"


class Interpolation(Record):
    kernel: Literal["bilinear"] = "bilinear"
    boundary: Literal["zero-extension"] = "zero-extension"


class Apodization(Interpolation):
    background: Literal["mean-per-view"] = "mean-per-view"
    window: Literal["raised-cosine-both-grids"] = "raised-cosine-both-grids"
    edge_px: Literal[32] = 32


class LowPass(Interpolation):
    background: Literal["mean-per-view"] = "mean-per-view"
    window: Literal["raised-cosine-both-grids"] = "raised-cosine-both-grids"
    source_edge_px: Literal[32] = 32
    target_edge_px: Literal[64] = 64
    filter: Literal["binomial-16-xy"] = "binomial-16-xy"


class Motion(Record):
    binning: int = Field(
        default=1, ge=1, le=1, description="Detector pixels per output pixel"
    )
    gain: Literal["declared", "none"] = "declared"
    dose_weight: bool = False


class Fit(Record):
    geometry: Literal["global"] = "global"
    tilt_axis_deg: float = Field(
        default=0.0, ge=-180, le=180, description="Nominal tilt axis in degrees"
    )


class Patch(Fit):
    correlation: Literal["standard", "low-dose"] = Field(
        default="standard",
        description="Choose 100-pixel patches or low-dose 164-pixel patches with bounded shifts.",
    )


class Reconstruction(Record):
    thickness_px: int = Field(
        default=64,
        ge=2,
        le=512,
        multiple_of=2,
        description="Even tomogram depth in voxels",
    )
    ctf: bool = False
    dose_weight: bool = False


class Relion(Reconstruction):
    thickness_px: Literal[128] = 128


class WarpVolume(Reconstruction):
    thickness_px: Literal[128] = 128


class Ctf(Record):
    window_px: Literal[256, 512] = Field(
        default=512, description="CTF fit window side. Extraction uses twice this side."
    )
    fit_phase: bool = False
    defocus_max_um: Literal[5, 8] = Field(
        default=5, description="Upper defocus search limit in micrometres"
    )
    voltage_kV: float = Field(
        default=300, ge=80, le=300, description="Acceleration voltage in kV"
    )
    cs_mm: float = Field(
        default=2.7, ge=0, le=10, description="Spherical aberration in mm"
    )
    amplitude_contrast: float = Field(
        default=0.07, ge=0, le=1, description="Amplitude fraction"
    )


class Original(Record):
    pixels: Literal["original"] = "original"


class Binary(Record):
    name: Name
    sha256: Sha
    variable: Name | None = None


class FileIdentity(Record):
    name: Name
    sha256: Sha | None
    state: Literal["verified", "missing", "different-build", "unusable"]


class Runtime(Record):
    installation: Literal[
        "built-in",
        "available",
        "missing",
        "different-build",
        "unusable",
        "not-applicable",
    ]
    files: list[FileIdentity]
    device: Literal[
        "cpu", "unchecked", "available", "unavailable", "busy", "not-applicable"
    ]

    assignment: dict[str, str | int | None] | None = None
    device_detail: str | None = None

    @property
    def ready(self) -> bool:
        return self.installation in ("built-in", "available") and self.device in (
            "cpu",
            "available",
        )


@dataclass(frozen=True)
class Profile:
    key: str
    operation: str
    producer: str
    build: str
    hardware: str
    role: str
    parameter_model: type[Record] | str
    products: tuple[str, ...]
    scope: str
    evidence: str
    verdict: Verdict = "unverified"
    binaries: tuple[Binary, ...] = ()
    wrappers: tuple[str, ...] = ()
    memory_mib: int = 512
    vram_mib: int = 0
    coupled: bool = False
    alternatives: tuple[str, ...] = ()
    worker_version: str | None = None

    @property
    def producer_build(self) -> str:
        """Keep a delegated worker's release distinct from its manager catalog."""
        return self.worker_version or self.build

    @property
    def options(self) -> type[Record]:
        # Some backend builders consume the catalog themselves. Load their
        # parameter types only when the profile is inspected or used.
        model = self.parameter_model
        if isinstance(model, str):
            module, name = model.split(".")
            cls = getattr(import_module(f".{module}", __package__), name)
            if not isinstance(cls, type) or not issubclass(cls, Record):
                raise TypeError("invalid backend parameter model")
            return cls
        return model

    def parameters(self, requested: Document) -> Document:
        values = self.options.model_validate(requested).model_dump(mode="json")
        # Keep the original effective parameter ledger for v1 jobs. Their
        # native command already specifies the 512-pixel default.
        if self.key == "warp.ctf" and "window_px" not in requested:
            values.pop("window_px")
        return values

    def demand(self) -> dict[str, int]:
        return {
            "threads": 1,
            "memory_mib": self.memory_mib,
            "gpus": int(self.hardware == GPU),
            "vram_mib": self.vram_mib,
        }

    def declaration(self) -> Document:
        schema = self.options.model_json_schema()
        for name, field in self.options.model_fields.items():
            if not field.is_required():
                schema["properties"][name]["default"] = field.get_default(
                    call_default_factory=True
                )
        return {
            "profile": self.key,
            "operation": self.operation,
            "producer": self.producer,
            "build": self.build,
            **({"producer_build": self.worker_version} if self.worker_version else {}),
            "wrappers": list(self.wrappers),
            "hardware": self.hardware,
            "parameters": schema,
            "resources": self.demand(),
            "required_roles": [self.role],
            "products": list(self.products),
            "coupled": self.coupled,
            "scope": self.scope,
            "qualification": self.verdict,
            "evidence": self.evidence,
            "alternatives": list(self.alternatives),
            "binaries": [x.model_dump() for x in self.binaries],
        }


def resolve(item: Binary) -> Path | None:
    # Use the same IMOD installation as earlier CPU attempts, even when
    # another distribution's tilt executable appears first on PATH.
    if item.name == "tilt" and (imod := os.environ.get("IMOD_DIR")):
        base = Path(imod)
        require(base.is_absolute(), "IMOD_DIR must be absolute")
        return base / "bin" / item.name
    # A package-specific installation may supply paths outside the common PATH.
    if item.variable and (configured := os.environ.get(item.variable)):
        path = Path(configured)
        require(path.is_absolute(), f"{item.variable} must be absolute")
        return path
    if item.variable and not item.variable.endswith("_LAUNCHER"):
        return None
    value = shutil.which(item.name)
    return Path(value).absolute() if value else None


def identify(item: Binary) -> FileIdentity:
    try:
        path = resolve(item)
        if path is None or not path.exists():
            return FileIdentity(name=item.name, sha256=None, state="missing")
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError("unusable executable")
        value = _binary_digest(path)
        return FileIdentity(
            name=item.name,
            sha256=value,
            state="verified" if value == item.sha256 else "different-build",
        )
    except (OSError, ValueError, RuntimeError):
        return FileIdentity(name=item.name, sha256=None, state="unusable")


@lru_cache(maxsize=32)
def _binary(path: Path, key: tuple[int, ...]) -> str:
    # The immutable runtime shared libraries can be tens of MB. Reuse their
    # digests only while both file identity and change timestamps are stable.
    return digest(path)


def _binary_digest(path: Path) -> str:
    path = path.resolve(strict=True)
    before = path.stat()
    key = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    )
    value = _binary(path, key)
    after = path.stat()
    require(
        key
        == (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ),
        "runtime changed during verification",
    )
    return value


def installation() -> list[FileIdentity]:
    """Bind every adapter and numerical helper, independent of installation path."""
    sources = _source_inventory(__file__)
    modules = (
        "numpy._core._multiarray_umath",
        "numpy.linalg._umath_linalg",
        "pydantic_core._pydantic_core",
    )
    runtime = [
        platform.python_implementation(),
        platform.python_version(),
        platform.machine(),
        np.__version__,
        pydantic.__version__,
        _binary_digest(Path(sys.executable)),
        *(
            (module, _binary_digest(Path(str(import_module(module).__file__))))
            for module in modules
        ),
    ]
    return [
        FileIdentity(
            name=name,
            sha256=hashlib.sha256(encode(value).encode()).hexdigest(),
            state="different-build"
            if name == "wedgetomo" and sources != _loaded_sources
            else "verified",
        )
        for name, value in (
            ("wedgetomo", (sources, _loaded_sources)),
            ("python-runtime", runtime),
        )
    ]


def imod_installation() -> FileIdentity:
    """Check the configured IMOD release and executable without invoking a backend."""
    marker = "IMOD installation"
    try:
        configured = os.environ.get("IMOD_DIR")
        path = resolve(TILT[0])
        if not configured or not path:
            return FileIdentity(name=marker, sha256=None, state="missing")
        base = Path(configured).resolve(strict=True)
        info = base / "VERSION"
        same = (
            path.samefile(base / "bin" / "tilt")
            and info.is_file()
            and info.stat().st_size <= 128
            and info.read_text().strip() == IMOD_RELEASE
        )
        return FileIdentity(
            name=marker,
            sha256=digest(info) if same else None,
            state="verified" if same else "different-build",
        )
    except (OSError, ValueError, RuntimeError):
        return FileIdentity(name=marker, sha256=None, state="unusable")


PROFILER = "4f9fbadb10d9bac443a651c2c9d22a0f6a8c6eb95cca170606233823f762ccb9"
CUPTI = "fccdc5fcc7c32f8cf4b3ed9b17f7f187a185a6fa0a5bcc06e3434cbd1687c808"


def _identity(name: str, path: Path | None, expected: str) -> FileIdentity:
    try:
        if path is None or not path.exists():
            return FileIdentity(name=name, sha256=None, state="missing")
        require(
            path.is_absolute() and path.is_file(), "expected absolute installation path"
        )
        sha = _binary_digest(path)
        return FileIdentity(
            name=name,
            sha256=sha,
            state="verified" if sha == expected else "different-build",
        )
    except (OSError, ValueError, RuntimeError):
        return FileIdentity(name=name, sha256=None, state="unusable")


def gpu_files(profile: Profile) -> list[FileIdentity]:
    import pwd

    home = Path(pwd.getpwuid(os.geteuid()).pw_dir)
    observer = os.environ.get("WEDGE_GPU_PROFILER")
    tracer = Path(observer) if observer else None
    cupti = tracer.parent / "libcupti.so.12" if tracer else None
    files = [
        _identity("wedge-trace.so", tracer, PROFILER),
        _identity("libcupti.so.12", cupti, CUPTI),
    ]
    if profile.key in WARP_GPU:
        root = home / "miniforge3/envs/wedge-warp"
        for item in WARP[1:]:
            invoked = root / "bin" / item.name
            files.append(_identity("invoked-" + item.name, invoked, item.sha256))
            try:
                path = resolve(item)
                require(
                    path and path.samefile(invoked) and path.parent == invoked.parent,
                    "unexpected Warp installation",
                )
            except (OSError, ValueError):
                files.append(
                    FileIdentity(
                        name=item.name + "-target",
                        sha256=None,
                        state="unusable"
                        if item.variable and os.environ.get(item.variable)
                        else "missing",
                    )
                )
        files.extend(
            _identity(name, root / "lib" / name, sha)
            for name, sha in WARP_LIBRARIES.items()
        )
    if profile.key in ("aretomo3.global", "warp.aretomo3", *native_profiles.ARETOMO):
        files.append(
            _identity("invoked-AreTomo3", home / "at/AreTomo3", ARETOMO[1].sha256)
        )
    if profile.key == "imod.tilt-gpu":
        # The verified shell launcher resolves these exact paths relative
        # to HOME. Hash them too, regardless of a separate discovery hint.
        cuda = home / "miniforge3/envs/wedge-cuda/lib"
        imod = home / "imod-build"
        files.extend(
            (
                _identity("invoked-tilt-gpu", imod / "tilt-gpu", TILT_GPU[1].sha256),
                _identity(
                    "tilt.adoc",
                    imod / "imod/autodoc/tilt.adoc",
                    "69cc5cec89d49a996d5b668e091e29171f270aadf367877d79f80edba1e6f9d6",
                ),
                _identity(
                    "libcudart.so.12",
                    cuda / "libcudart.so.12",
                    "a8fe0bbc9beba7e2f751fcd30ccd7943073b5c2458752acf8a06f4541609960b",
                ),
                _identity(
                    "libcufft.so.11",
                    cuda / "libcufft.so.11",
                    "8615db8574ae57b490200964ac25147dd231b3bf82a2bb19c91b619c29034d94",
                ),
            )
        )
        try:
            worker = resolve(TILT_GPU[1])
            require(
                worker is not None and worker.samefile(imod / "tilt-gpu"),
                "unexpected IMOD GPU worker",
            )
        except (OSError, ValueError):
            files.append(
                FileIdentity(
                    name="launcher-target",
                    sha256=None,
                    state="missing"
                    if not os.environ.get("WEDGE_TILT_WORKER")
                    else "unusable",
                )
            )
    return files


def runtime(profile: Profile) -> Runtime:
    if profile.verdict == NO:
        return Runtime(installation="not-applicable", files=[], device="not-applicable")
    files = [identify(item) for item in profile.binaries]
    if profile.key in native_profiles.RELION:
        from . import relion_dependencies

        files.extend(relion_dependencies.identities(profile.key))
    if profile.key in native_profiles.ETOMO:
        from . import warp_etomo_env

        value = None
        state: Literal["missing", "different-build", "verified", "unusable"] = "missing"
        try:
            runtime_flags = warp_etomo_env.discover(os.environ)
            state = "unusable"
            # Ordered closure includes the headless Java runtime, IMOD
            # templates and scripts, libraries and delegated programs.
            paths = warp_etomo_env.dependencies(runtime_flags)
            value = hashlib.sha256("".join(h for _, h in paths).encode()).hexdigest()
            state = (
                "verified"
                if value == native_profiles.ETOMO_DIGEST
                else "different-build"
            )
        except (ValueError, OSError):
            pass
        files.append(
            FileIdentity(name="Etomo-5.1.12-runtime", sha256=value, state=state)
        )
    if profile.key in native_profiles.IMOD:
        configured_dir = os.environ.get("IMOD_DIR")
        for name in native_profiles.TOOLS[profile.key]:
            doc = f"{name}.adoc"
            path = Path(configured_dir) / "autodoc" / doc if configured_dir else None
            files.append(_identity(doc, path, native_profiles.AUTODOC[name]))
    if profile.key == "imod.tilt":
        files.append(imod_installation())
    if profile.key == "warp.import":
        import pwd

        home = Path(pwd.getpwuid(os.geteuid()).pw_dir)
        invoked = home / "miniforge3/envs/wedge-warp/bin/WarpTools"
        files.append(_identity("invoked-WarpTools", invoked, WARP[1].sha256))
        try:
            configured = resolve(WARP[1])
            require(configured == invoked, "unexpected WarpTools installation")
        except (OSError, ValueError):
            files.append(
                FileIdentity(
                    name="WarpTools-target",
                    sha256=None,
                    state="unusable"
                    if os.environ.get("WEDGE_WARP_TOOLS")
                    else "missing",
                )
            )
    physical = profile.hardware == GPU and profile.verdict == READY
    if physical:
        files.extend(gpu_files(profile))
    files.extend(installation())
    states = {item.state for item in files}
    status = Runtime(
        installation="built-in"
        if not profile.binaries and states == {"verified"}
        else "different-build"
        if "different-build" in states
        else "unusable"
        if "unusable" in states
        else "missing"
        if "missing" in states
        else "available",
        files=files,
        device="cpu" if profile.hardware == CPU else "unchecked",
    )
    if physical:
        from . import gpu_lease

        if status.installation == "available":
            current = gpu_lease.readiness(profile.memory_mib, profile.vram_mib)
            return status.model_copy(
                update={
                    "device": current.state,
                    "assignment": current.board.record() if current.board else None,
                    "device_detail": current.reason,
                }
            )
        return status.model_copy(
            update={
                "device": "unavailable",
                "device_detail": "Configure the qualified launcher, worker and CUPTI profiler.",
            }
        )
    return status


WARP_LIBRARIES = {
    "libNativeAcceleration.so": "104a2ad781c5e6c4b0ecb840a4c8027794532e09427760398d011ad271208649",
    "libcudart.so.12": "a8fe0bbc9beba7e2f751fcd30ccd7943073b5c2458752acf8a06f4541609960b",
    "libcufft.so.11": "8615db8574ae57b490200964ac25147dd231b3bf82a2bb19c91b619c29034d94",
}
WARP = (
    Binary(
        name="WarpTools",
        sha256="a88be44063aeb36c43ea66cc54432ddd44878f49587a91c1ca6e16c7593e2d64",
        variable="WEDGE_WARP_LAUNCHER",
    ),
    Binary(
        name="WarpTools",
        sha256="a6581093a49bcffb2ad07fba6e217c191146cef870f52c9e2db4317bc094c4a2",
        variable="WEDGE_WARP_TOOLS",
    ),
    Binary(
        name="WarpWorker2",
        sha256="262e21fd436339f7db78f75e0a5aae83d114d73557e97fe30d8dcf8b99469759",
        variable="WEDGE_WARP_WORKER",
    ),
)
ARETOMO = (
    Binary(
        name="AreTomo3",
        sha256="3f4fca8d805185b826edb8b59a542e47c0d16b96bb7000b99caafe96f5c2bfde",
        variable="WEDGE_AT_LAUNCHER",
    ),
    Binary(
        name="AreTomo3",
        sha256="a3455e1b4874e36c8e976df2e76cb47da0c5c82ef2edb0c0f3ea7f00f0adc610",
        variable="WEDGE_AT_WORKER",
    ),
)
IMOD = (
    Binary(
        name="tiltalign",
        sha256="e1688b67d57967a6377580b0ea3f89de8a32b6ee6401c2c37472838b28a8d022",
    ),
)
TILT_GPU = (
    Binary(
        name="tilt-gpu",
        sha256="6f6935b9809172bfaf6f4fdd57dec6f8753482e555aa6dd0d72f2943a879c8b6",
        variable="WEDGE_TILT_LAUNCHER",
    ),
    Binary(
        name="tilt-gpu",
        sha256="8e8b7abbee9af56dcb7ff6f6f62e72dd2a8c8f524fc9dd6e5f56b27fa8cc37cc",
        variable="WEDGE_TILT_WORKER",
    ),
)
TILT = (
    Binary(
        name="tilt",
        sha256="aaec5ca8547d87e99c818dc507f1f1b2142c6cbf3cd47ba6774525f78b1d541d",
    ),
)
RELION = (
    Binary(
        name="relion_tomo_reconstruct_tomogram",
        sha256="85da6cb1d75545c5369307e4d688f615f657f23a87eec3f4d6d351d1c19acb0c",
    ),
)

G0 = "docs/stages/stage-4/baseline.md"
G2 = "docs/stages/stage-4/services.md"
G3 = "docs/stages/stage-4/intake.md"
G4 = "docs/stages/stage-4/gpu.md"
ADAPTER = "wedge.science/1"
WARP_RELEASE = "2.0.0dev41"
RELION_RELEASE = "5.1.1 e7823d2"
IMOD_RELEASE = "5.1.12"


def _profiles() -> tuple[Profile, ...]:
    return (
        *native_profiles.profiles(),
        Profile(
            "wedge.coordinates",
            "evaluate",
            "wedgetomo",
            __version__,
            CPU,
            "alignment",
            Coordinates,
            ("coordinates.json",),
            "Forward rigid or bilinear field. Inverse requires rigid geometry.",
            G2,
            "fully-supported",
        ),
        Profile(
            "wedge.rigid-table",
            "export",
            "wedgetomo",
            __version__,
            CPU,
            "alignment",
            RigidTable,
            ("rigid.json",),
            "Centered physical rotation and shift. Local fields cannot be exported losslessly.",
            G2,
            "fully-supported",
            alternatives=("wedge.coordinates",),
        ),
        Profile(
            "wedge.exclude",
            "exclude",
            "wedgetomo",
            __version__,
            CPU,
            "series",
            Exclusions,
            ("view selection",),
            "Keep acquisition doses and at least one included view. Reject volume inputs.",
            G2,
            "fully-supported",
        ),
        Profile(
            "wedge.integrate",
            "integrate",
            "wedgetomo",
            __version__,
            CPU,
            "movies",
            Integration,
            ("integrated views",),
            "Apply the verified gain, sum all static frames and bin by exact integer area sums. No motion correction.",
            G3,
            "fully-supported",
            memory_mib=2048,
        ),
        Profile(
            "wedge.stack",
            "stack",
            "wedgetomo",
            __version__,
            CPU,
            "views",
            Assembly,
            ("stack.mrc",),
            "Assemble unweighted views in the declared projection order, preserving all exposures.",
            G3,
            "fully-supported",
            memory_mib=1024,
        ),
        Profile(
            "wedge.resample",
            "resample",
            "wedgetomo",
            __version__,
            CPU,
            "alignment",
            Interpolation,
            ("aligned.mrc",),
            "Apply an equal-pitch rigid fit once with bilinear sampling and zero extension. Retain the source.",
            G3,
            "fully-supported",
            memory_mib=1024,
        ),
        Profile(
            "wedge.apodize",
            "resample",
            "wedgetomo",
            __version__,
            CPU,
            "alignment",
            Apodization,
            ("aligned.mrc",),
            "Subtract each projection mean, taper 32 pixels on both 512-square grids and apply one bilinear rigid alignment. Attenuates margins.",
            "docs/stages/stage-4/geometry.md",
            READY,
            memory_mib=1024,
        ),
        Profile(
            "wedge.lowpass",
            "resample",
            "wedgetomo",
            __version__,
            CPU,
            "alignment",
            LowPass,
            ("aligned.mrc",),
            "Structural control on 512-square grids. Subtract each mean, taper 32 pixels, align once, apply order-16 binomial smoothing in X and Y, then taper 64 pixels. Attenuates fine detail and margins.",
            "docs/stages/stage-4/mixed.md",
            READY,
            memory_mib=1024,
        ),
        Profile(
            "warp.motion",
            "motion",
            "WarpWorker2",
            WARP_RELEASE,
            GPU,
            "movies",
            Motion,
            ("corrected views", "trajectories"),
            "Calibrated MRC or TIFF movies, global shifts and complete frames. Optional per-movie dose weighting retains the unweighted sum.",
            "docs/stages/stage-4/warp.md",
            READY,
            binaries=WARP,
            wrappers=("WarpTools fs_motion",),
            memory_mib=3072,
            vram_mib=4096,
        ),
        Profile(
            "warp.ctf",
            "estimate-ctf",
            "WarpWorker2",
            WARP_RELEASE,
            GPU,
            "views",
            Ctf,
            ("CTF estimates",),
            "Global CTF at 300 kV and Cs 2.7 mm. Minimum 1024 pixels per side for the 512-pixel window. Explicit 256 for the 512-square optical control. Depth hand unchanged.",
            "docs/stages/stage-4/warp.md",
            READY,
            binaries=WARP,
            wrappers=("WarpTools fs_ctf",),
            memory_mib=2048,
            vram_mib=2048,
        ),
        Profile(
            "imod.bead",
            "align",
            "tiltalign",
            IMOD_RELEASE,
            CPU,
            "series",
            Fit,
            ("global fit", "residuals"),
            "Requires unresampled images and corresponding bead identities.",
            G0,
            binaries=IMOD,
            alternatives=("imod.patch",),
        ),
        Profile(
            "imod.patch",
            "align",
            "tiltalign",
            IMOD_RELEASE,
            CPU,
            "series",
            Patch,
            ("patch trajectories", "global fit"),
            "Fixed nonzero axis, 4 × 4 interior patches and an unweighted 512-square stack. Choose standard or low-dose correlation.",
            "docs/stages/stage-4/geometry.md",
            READY,
            memory_mib=1024,
            binaries=(
                Binary(
                    name="tiltxcorr",
                    sha256="03533284c2899cf07caa984b34865149ed7f724000ca28f68d48deeba13cbe5b",
                ),
                *IMOD,
                Binary(
                    name="xftoxg",
                    sha256="daefd9b46c98e91cf5b5a5f25dae9c7e95598a5563cb2c77417d35e603ae7fa5",
                ),
                Binary(
                    name="newstack",
                    sha256="44c5bbc2b1def3888257bf8209df5385b63e18a56c094aaf3fccd30173fdc7c3",
                ),
                Binary(
                    name="imodchopconts",
                    sha256="ec71f81d7bc9ac1ad2063a34b5ada8b50efac1413b893b8355f127ad581d1ac1",
                ),
                Binary(
                    name="model2point",
                    sha256="928d172c4bbbcba53bbe8dd08bea353d2d682deeb8e1f6528edc758af58b35f1",
                ),
                Binary(
                    name="xfproduct",
                    sha256="263792823df838d8308326aa560ca891adfa8b108579b8ec2ad2da9d57b33d20",
                ),
            ),
        ),
        Profile(
            "aretomo3.global",
            "align",
            "AreTomo3",
            "2.2.2",
            GPU,
            "series",
            Fit,
            ("global fit", "native reconstruction"),
            "Command 1, fixed nonzero axis and coupled uncorrected WBP. Requires 512-square Warp sums with exact half partners.",
            "docs/stages/stage-4/geometry.md",
            READY,
            binaries=ARETOMO,
            memory_mib=2048,
            vram_mib=2048,
            coupled=True,
            alternatives=("imod.patch",),
        ),
        Profile(
            "imod.tilt",
            "reconstruct",
            "tilt",
            IMOD_RELEASE,
            CPU,
            "alignment",
            Reconstruction,
            (
                "reconstruction.mrc",
                "tilt-raw.mrc",
                "angles.tlt",
                "tilt.in",
                "tilt-input.mrc",
            ),
            "One fixed global alignment, linear CPU ramp, even unweighted projections, no CTF correction.",
            G3,
            verdict=READY,
            binaries=TILT,
            memory_mib=1536,
        ),
        Profile(
            "imod.tilt-gpu",
            "reconstruct",
            "tilt-gpu",
            IMOD_RELEASE,
            GPU,
            "alignment",
            Reconstruction,
            (
                "reconstruction.mrc",
                "tilt-raw.mrc",
                "angles.tlt",
                "tilt.in",
                "tilt-input.mrc",
                "gpu.json",
                "kernels.cuda.gz",
            ),
            "Fixed global alignment, linear unweighted backprojection. Requires a local GPU and attributable CUDA kernels. CPU fallback is forbidden.",
            G4,
            verdict=READY,
            binaries=TILT_GPU,
            memory_mib=1536,
            vram_mib=2048,
            alternatives=("imod.tilt",),
        ),
        Profile(
            "relion.cpu",
            "reconstruct",
            "relion_tomo_reconstruct_tomogram",
            RELION_RELEASE,
            CPU,
            "alignment",
            Relion,
            (
                "tilt-input.mrc",
                "global.star",
                "views.star",
                "relion-sections.json",
                "relion.log",
                "relion-raw.mrc",
                "reconstruction.mrc",
            ),
            "Fixed 512-square alignment, 128 slices. Unweighted linear rays with per-image DC subtraction and no CTF treatment.",
            "docs/stages/stage-4/geometry.md",
            READY,
            binaries=RELION,
            memory_mib=1024,
        ),
        Profile(
            "relion.native-gpu",
            "reconstruct",
            "relion_tomo_reconstruct_tomogram",
            RELION_RELEASE,
            GPU,
            "alignment",
            Reconstruction,
            (),
            "This build implements CPU tomography. Classification and delegated software do not provide this operation.",
            G0,
            "unsupported",
            alternatives=("relion.cpu", "imod.tilt-gpu"),
        ),
        Profile(
            "warp.import",
            "import-alignment",
            "WarpTools",
            WARP_RELEASE,
            CPU,
            "alignment",
            Original,
            ("ts-alignment.zip",),
            "Import an IMOD patch or AreTomo3 global fit for the original 512-square Warp averages and verify the physical offsets in saved XML.",
            "docs/stages/stage-4/geometry.md",
            READY,
            binaries=WARP[:2],
            memory_mib=1024,
        ),
        Profile(
            "warp.reconstruct",
            "reconstruct",
            "WarpWorker2",
            WARP_RELEASE,
            GPU,
            "alignment",
            WarpVolume,
            ("reconstruction.mrc", "ts-native.zip"),
            "Use a verified Warp import, calibrated positive defocus hand, per-view optics and prior dose. Enable both corrections. 512-square, 128 deep.",
            "docs/stages/stage-4/geometry.md",
            READY,
            binaries=WARP,
            wrappers=("WarpTools ts_reconstruct",),
            memory_mib=3072,
            vram_mib=3072,
        ),
    )


REGISTRY = {p.key: p for p in _profiles()}


def get(key: str) -> Profile:
    require(key in REGISTRY, f"unsupported scientific profile {key}")
    return REGISTRY[key]


def discover(key: str | None = None) -> Document:
    profiles = (get(key),) if key else tuple(REGISTRY.values())
    return {
        "format": "wedge.discovery/1",
        "adapter": ADAPTER,
        "profiles": [
            {**p.declaration(), "runtime": runtime(p).model_dump(mode="json")}
            for p in profiles
        ],
    }


def _matrix_producer(profile: Profile) -> str:
    worker = f"{profile.producer} {profile.producer_build}"
    if profile.key not in native_profiles.WARP:
        return " → ".join((*profile.wrappers, worker))

    # A frame job chooses one manager command. Tilt CTF runs two separate
    # queues. Name the delegated fitter in addition to the measured worker.
    from .warp_device import DELEGATED, STEPS

    stages = [
        f"WarpTools {' or '.join(choices)} → {worker}"
        for (key, _), choices in STEPS.items()
        if key == profile.key
    ]
    route = ", then ".join(stages)
    if profile.key in native_profiles.ETOMO:
        route += f" → IMOD Etomo {IMOD_RELEASE} (CPU)"
    elif profile.key == DELEGATED:
        route += f" → AreTomo3 {get(native_profiles.AT_FIT).build} (CUDA)"
    return route


def matrix() -> str:
    rows = [
        "# Stage 6 operation profiles",
        "",
        "Generated by `wedge science matrix`. The inherited profiles retain their Stage 4 limits. Qualification applies only to the stated operation and build. A request also needs a successful preview and available resources.",
        "",
        "| Profile | Producer and build | Hardware | Input | Outputs | Qualification | Limits |",
        "|---|---|---|---|---|---|---|",
    ]
    for p in REGISTRY.values():
        producer = _matrix_producer(p)
        products = ", ".join(p.products) or "none"
        if p.coupled:
            products += " (coupled)"
        rows.append(
            f"| `{p.key}` | {producer} | {p.hardware} | {p.role} | {products} | [{p.verdict}](../../../{p.evidence}) | {p.scope} |"
        )
    return "\n".join(rows) + "\n"
