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

from . import __version__, _loaded_sources, _source_inventory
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
LOCAL_GPU = WARP_KEYS | {"imod.tilt-gpu"}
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


class Ctf(Record):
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
    options: type[Record]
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

    def parameters(self, requested: Document) -> Document:
        return self.options.model_validate(requested).model_dump(mode="json")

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
        value = digest(path)
        return FileIdentity(
            name=item.name,
            sha256=value,
            state="verified" if value == item.sha256 else "different-build",
        )
    except (OSError, ValueError):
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
    if profile.key in WARP_KEYS:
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
    if profile.key == "imod.tilt":
        files.append(imod_installation())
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
            "Global CTF per unweighted view at 300 kV, Cs 2.7 mm and contrast 0.07 or 0.10. The fit leaves depth hand unchanged.",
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
            Fit,
            ("patch trajectories", "global fit"),
            "Requires unresampled stack and fixed tilt angles.",
            G0,
            binaries=(
                Binary(
                    name="tiltxcorr",
                    sha256="03533284c2899cf07caa984b34865149ed7f724000ca28f68d48deeba13cbe5b",
                ),
                *IMOD,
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
            "Command 1 performs a coupled fit and reconstruction. Requires exact stack partners.",
            G0,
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
            Reconstruction,
            ("tomogram",),
            "Requires fixed alignment and physical frame. Verify weighting and hand.",
            G0,
            binaries=RELION,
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
            ("tilt series XML",),
            "Requires exact original movie identities and a supported transform convention.",
            G0,
            binaries=WARP,
        ),
        Profile(
            "warp.reconstruct",
            "reconstruct",
            "WarpWorker2",
            WARP_RELEASE,
            GPU,
            "alignment",
            Reconstruction,
            ("tomogram",),
            "Requires validated movie identities, sampling, field direction and hand.",
            G0,
            binaries=WARP,
            wrappers=("WarpTools ts_reconstruct",),
            memory_mib=2048,
            vram_mib=2048,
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


def matrix() -> str:
    rows = [
        "# Stage 4 operation profiles",
        "",
        "Generated by `wedge science matrix`. Qualification applies only to the stated operation and build. A request also needs a successful preview and available resources.",
        "",
        "| Profile | Producer and build | Hardware | Input | Outputs | Qualification | Limits |",
        "|---|---|---|---|---|---|---|",
    ]
    for p in REGISTRY.values():
        producer = " → ".join((*p.wrappers, p.producer)) + " " + p.build
        products = ", ".join(p.products) or "none"
        if p.coupled:
            products += " (coupled)"
        rows.append(
            f"| `{p.key}` | {producer} | {p.hardware} | {p.role} | {products} | [{p.verdict}](../../../{p.evidence}) | {p.scope} |"
        )
    return "\n".join(rows) + "\n"
